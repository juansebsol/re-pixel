//! Fine detail only. The other diffusion models have their own memory requirements.
use super::{
    AiError, ErrorKind, LoadedDiffusion, LoadedModel, Output, Path, Request, RunContext, TransformerEngine, Turns, card_failed, guarded, linux_shared_gpu,
};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

// Linux reports the percentage of time all productive work stalled on memory over the last ten seconds.
fn stalled(text: &str) -> bool {
    text.lines()
        .find_map(|line| line.strip_prefix("full avg10="))
        .and_then(|values| values.split_whitespace().next()?.parse::<f32>().ok())
        .is_some_and(|percent| percent >= 1.0)
}

/// Already synchronized here. Return idle pages and leave a frame for the desktop during sustained stalls.
pub(crate) fn ease_pressure(device: &super::BurnDevice) {
    if super::apple_vulkan() && std::fs::read_to_string("/proc/pressure/memory").is_ok_and(|text| stalled(&text)) {
        device.memory_cleanup();
        std::thread::sleep(std::time::Duration::from_millis(16));
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MemoryMode {
    Fixed(Turns),
    Adaptive,
}

impl MemoryMode {
    pub(super) fn current() -> Self {
        static MODE: std::sync::LazyLock<MemoryMode> =
            std::sync::LazyLock::new(|| MemoryMode::select(linux_shared_gpu(), std::env::var("REPIXEL_FINE_DETAIL_MEMORY").as_deref().ok()));
        *MODE
    }

    fn select(integrated_linux: bool, setting: Option<&str>) -> Self {
        if !integrated_linux {
            return Self::Fixed(Turns::for_this_computer());
        }
        match setting {
            Some("unified") => Self::Fixed(Turns::Off),
            Some("auto") => Self::Adaptive,
            _ => Self::Fixed(Turns::On),
        }
    }

    pub(super) fn turns(self) -> Turns {
        match self {
            Self::Fixed(turns) => turns,
            Self::Adaptive => Turns::Off,
        }
    }

    pub(super) fn load<T>(self, mut attempt: impl FnMut(Turns) -> Result<T, AiError>) -> Result<T, AiError> {
        match attempt(self.turns()) {
            Err(e) if self == Self::Adaptive && exhausted(&e) => attempt(Turns::On),
            result => result,
        }
    }
}

const EXHAUSTED: &str = "The graphics card ran out of memory.";

pub(super) fn out_of_memory() -> AiError {
    AiError::new(ErrorKind::Provider, EXHAUSTED)
}

pub(super) fn allocation_failure(message: &str) -> bool {
    let compact: String = message.chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect();
    ["outofmemory", "outofdevicememory", "outofhostmemory", "memoryallocationfailed", "cantallocatebufferofsize"].iter().any(|s| compact.contains(s))
}

pub(super) fn exhausted(error: &AiError) -> bool {
    error.kind == ErrorKind::Provider && error.message == EXHAUSTED
}

// Burn and wgpu can report allocation failures by unwinding. Keep their raw diagnostics out of user-facing errors.
pub(super) fn gpu_work<T>(device: &super::BurnDevice, stage: &str, work: impl FnOnce() -> T) -> Result<T, AiError> {
    catch_unwind(AssertUnwindSafe(work)).map_err(|payload| {
        let message = payload.downcast_ref::<String>().map(String::as_str).or_else(|| payload.downcast_ref::<&str>().copied()).unwrap_or_default();
        if allocation_failure(message) { out_of_memory() } else { card_failed(device, stage) }
    })
}

pub(super) fn load(weights: &Path) -> Result<Box<dyn LoadedModel>, AiError> {
    let mode = MemoryMode::current();
    let engine = TransformerEngine::from_env();
    let model = mode.load(|turns| LoadedDiffusion::load_taking_turns(weights, true, engine, turns))?;
    if mode == MemoryMode::Adaptive { Ok(Box::new(Adaptive { weights: weights.to_owned(), model: Some(model) })) } else { Ok(Box::new(model)) }
}

/// Keep the lease until cleanup finishes so another model cannot acquire this stream mid-cleanup.
pub(super) fn reclaim(stream: &super::Lease) {
    let _ = guarded(|| {
        stream.executes(|| {
            let device = super::device();
            // Cleanup must still run if the driver repeats the original allocation error.
            let _ = device.sync();
            device.memory_cleanup();
        })
    });
}

/// After a failed reload the slot stays empty so a later request can try loading in low memory mode again.
struct Adaptive {
    weights: PathBuf,
    model: Option<LoadedDiffusion>,
}

fn run_tile<M, T>(
    slot: &mut Option<M>,
    mut draw: impl FnMut(&mut M) -> Result<T, AiError>,
    resident: impl FnOnce(&M) -> bool,
    reload: impl FnOnce(Option<M>) -> Result<M, AiError>,
) -> Result<T, AiError> {
    if let Some(model) = slot {
        let result = draw(model);
        if !result.as_ref().is_err_and(exhausted) || !resident(model) {
            return result;
        }
    }
    let replacement = reload(slot.take())?;
    draw(slot.insert(replacement))
}

impl LoadedModel for Adaptive {
    fn run(&mut self, request: &Request, ctx: &RunContext) -> Result<Vec<Output>, AiError> {
        ctx.check_cancelled()?;
        run_tile(
            &mut self.model,
            |model| model.run(request, ctx),
            |model| model.turns() == Turns::Off,
            |previous| {
                if let Some(LoadedDiffusion { transformer, vae, stream, .. }) = previous {
                    drop((transformer, vae));
                    reclaim(&stream);
                    ctx.check_cancelled()?;
                    ctx.notice("Fine detail ran out of GPU memory. Retrying in low memory mode.");
                }
                LoadedDiffusion::load_taking_turns(&self.weights, true, TransformerEngine::Burn, Turns::On)
            },
        )
    }

    fn memory_bytes(&self) -> Option<u64> {
        self.model.as_ref().map_or(Some(0), LoadedModel::memory_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_recent_system_wide_memory_stalls_trigger_cleanup() {
        assert!(stalled("some avg10=8.50 avg60=2.00\nfull avg10=3.21 avg60=0.00"));
        assert!(!stalled("some avg10=8.50 avg60=2.00\nfull avg10=0.00 avg60=9.10"));
        assert!(!stalled("full avg10=?"));
    }

    #[test]
    fn sync_failure_releases_the_resident_model_and_retries_only_once() {
        use std::rc::Rc;
        let first = Rc::new(Turns::Off);
        let weak = Rc::downgrade(&first);
        let mut slot = Some(first);
        let mut attempts = Vec::new();
        let mut reloads = 0;
        for _ in 0..2 {
            let result = run_tile(
                &mut slot,
                |model| {
                    attempts.push(**model);
                    if **model == Turns::Off { Err(AiError::from(crate::Fault::Failed("a block: OutOfMemory".into()))) } else { Ok(42) }
                },
                |model| **model == Turns::Off,
                |previous| {
                    drop(previous);
                    assert!(weak.upgrade().is_none());
                    reloads += 1;
                    Ok(Rc::new(Turns::On))
                },
            );
            assert_eq!(result, Ok(42));
        }
        assert_eq!(attempts, [Turns::Off, Turns::On, Turns::On]);
        assert_eq!(reloads, 1);
        let failed: Result<(), _> =
            run_tile(&mut slot, |_| Err(out_of_memory()), |model| **model == Turns::Off, |_| Err(AiError::invalid("unexpected second reload")));
        assert_eq!(failed, Err(out_of_memory()));
    }

    #[test]
    fn wider_scales_and_decoder_are_counted() {
        use crate::runner::{decoder_budget, scaled_bytes};
        for block in [16, 32] {
            let file = (block + 2) * 10;
            assert_eq!(scaled_bytes(file, block + 2, block, true), file);
            assert_eq!(scaled_bytes(file, block + 2, block, false), file + 20);
        }
        let (file, work) = decoder_budget(100, 128, false);
        let (half_file, half_work) = decoder_budget(100, 128, true);
        assert!(file > half_file && work > half_work);
    }

    #[test]
    fn only_automatic_mode_on_integrated_linux_retries_an_allocation_failure() {
        let failed = crate::Fault::Failed("can't allocate buffer of size: 268435456".into());
        assert!(exhausted(&AiError::from(failed)));
        let mut attempts = Vec::new();
        let oom: Result<(), AiError> = gpu_work(&crate::runner::device(), "loading", || std::panic::resume_unwind(Box::new("VK_ERROR_OUT_OF_DEVICE_MEMORY")));
        assert_eq!(MemoryMode::select(true, None), MemoryMode::Fixed(Turns::On));
        let result = MemoryMode::select(true, Some("auto")).load(|turns| {
            attempts.push(turns);
            oom.clone()
        });
        assert!(result.is_err_and(|e| exhausted(&e)));
        assert_eq!(attempts, [Turns::Off, Turns::On]);
        for mode in [MemoryMode::select(true, Some("low")), MemoryMode::select(true, Some("unified")), MemoryMode::select(false, None)] {
            attempts.clear();
            let _ = mode.load(|turns| {
                attempts.push(turns);
                oom.clone()
            });
            assert_eq!(attempts, [mode.turns()]);
        }
    }

    #[test]
    fn automatic_mode_recovers_and_explicit_modes_stay_fixed() {
        let attempt = |turns| match turns {
            Turns::Off => {
                gpu_work(&crate::runner::device(), "loading", || std::panic::resume_unwind(Box::new(String::from("out of device memory allocating a buffer"))))
            }
            Turns::On => Ok(turns),
        };
        assert_eq!(MemoryMode::select(true, Some("auto")).load(attempt), Ok(Turns::On));
        assert!(MemoryMode::select(true, Some("unified")).load(attempt).is_err());
        assert_eq!(MemoryMode::select(true, Some("low")).turns(), Turns::On);
        assert_eq!(MemoryMode::select(false, Some("unified")).turns(), Turns::for_this_computer());
    }

    #[test]
    fn other_failures_are_returned_without_retry() {
        let mut attempts = 0;
        let result: Result<(), _> = MemoryMode::Adaptive.load(|_| {
            attempts += 1;
            gpu_work(&crate::runner::device(), "encoding", || std::panic::resume_unwind(Box::new("device lost")))
        });
        assert_eq!(attempts, 1);
        assert_eq!(result, Err(card_failed(&crate::runner::device(), "encoding")));
    }
}
