//! Whether this computer has room for a large model: its memory, its graphics card's own memory on a PC, and free disk
//! for the files an install writes. What cannot be read is not guessed: an unknown memory or disk figure refuses
//! nothing, and a PC whose graphics card's memory cannot be read is refused, since nothing else shows it is enough,
//! unless the person says the card has enough and accepts the risk ([`UnreadCard`]). A card whose memory is read and is
//! too small is refused outright.

use repixel_core::{FineDetailVersion, UpscaleModel};
use repixel_upscale_diffusion::GpuBuffer;
use std::path::{Path, PathBuf};

use crate::card::{self, Card};

/// The least memory a [`Large`] model is installed and run with, from the fine-detail model: a run peaks at 8.5–9 GB, and below this a Mac
/// swaps and becomes many times slower (the repository owner's decision, docs/design/kandinsky-imagesr.md). A PC
/// needs as much: the transformer waits in it, about 4.4 GB, while the graphics card works on the VAE.
pub const FINE_DETAIL_MIN_MEMORY: u64 = 16 << 30;
/// The least memory a PC needs for the fine-detail model's light version: about 2.3 GB of it waits in the PC's memory instead of
/// 4.4 GB, and all else is as for the full version, whose app held at most 5.1 GB on an RTX 3070 PC. A Mac needs as much as for
/// the full version: its graphics card shares the memory, and a run of the light version peaks at 6.8 GB, more than a Mac
/// with 8 GB has to spare.
pub const FINE_DETAIL_LIGHT_MIN_PC_MEMORY: u64 = 8 << 30;
/// The least memory of its own a PC's graphics card needs for a [`Large`] model, from the fine-detail model. It takes turns with the
/// VAE on the card and goes to it a block at a time, and the VAE makes its large layers in strips, so a 1024-px tile
/// holds about 2.5 GB of Burn's memory at the peak (measured through Burn on an Apple M4,
/// docs/progress/2026-12-11-fine-detail-4gb-card.md), which leaves Windows and the graphics runtime their share of
/// 4 GB. It was 8 GB until then, when the whole transformer went to the card for its step.
pub const FINE_DETAIL_MIN_CARD_MEMORY: u64 = 4 << 30;
/// Windows and Linux can report less RAM than installed because hardware reserves part of it.
const PC_MEMORY_KEPT: u64 = 1 << 30;
/// What a card's driver must record for it to count as [`FINE_DETAIL_MIN_CARD_MEMORY`]: 4 GB cards record 4 GB; half
/// a gigabyte under is left for a driver that leaves out what it keeps for itself, and the next smaller cards have 3 GB.
const CARD_MEMORY_SEEN: u64 = FINE_DETAIL_MIN_CARD_MEMORY - (512 << 20);
/// The large models these rules are for, as a person reads them. The dust model holds less of a card than Fine detail (2 GB
/// at a 768-px tile's peak, taking turns, docs/design/dust-and-scratches.md) and a run of it peaks at 6.5 GB of a Mac's
/// memory, so what Fine detail needs is enough for it too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Large {
    FineDetail,
    FineDetailLight,
    Dust,
}

impl Large {
    fn name(self) -> &'static str {
        match self {
            Large::FineDetail => "Fine detail",
            Large::FineDetailLight => "The light version of Fine detail",
            Large::Dust => "The dust and color model",
        }
    }

    /// The rules an upscale model must meet, for one that has any.
    pub(crate) fn of(model: UpscaleModel) -> Option<Large> {
        match FineDetailVersion::of(model)? {
            FineDetailVersion::Full => Some(Large::FineDetail),
            FineDetailVersion::Light => Some(Large::FineDetailLight),
        }
    }

    /// The least memory the model needs of a computer of `system`.
    fn memory(self, system: System) -> u64 {
        let installed = match (self, system) {
            (Large::FineDetailLight, System::Windows | System::LinuxDedicated | System::Other) => FINE_DETAIL_LIGHT_MIN_PC_MEMORY,
            _ => FINE_DETAIL_MIN_MEMORY,
        };
        installed - if system == System::Mac { 0 } else { PC_MEMORY_KEPT }
    }

    fn is_short_of_memory(self, computer: &Computer) -> bool {
        computer.memory.is_some_and(|m| m < self.memory(computer.system))
    }
}

pub(crate) fn recommended_here() -> FineDetailVersion {
    #[cfg(debug_assertions)]
    if let Some(pc) = Computer::pretended() {
        return recommended(pc.memory, || pc.system);
    }
    recommended(computer_memory(), System::here)
}

fn recommended(memory: Option<u64>, system: impl FnOnce() -> System) -> FineDetailVersion {
    let Some(bytes) = memory else { return FineDetailVersion::Full };
    let only_light = |s| (Large::FineDetailLight.memory(s)..Large::FineDetail.memory(s)).contains(&bytes);
    // Linux opens the GPU to identify shared memory. Only probe when a dedicated GPU would change the choice.
    if only_light(System::LinuxDedicated) && only_light(system()) { FineDetailVersion::Light } else { FineDetailVersion::Full }
}

/// Free disk kept beyond what an install writes, so the disk is never filled to the last byte.
pub(crate) const DISK_MARGIN: u64 = 512 << 20;

/// The systems a [`Large`] model is judged for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum System {
    /// A Mac: its graphics card shares the computer's memory.
    Mac,
    /// A Windows PC: its graphics card has memory of its own, which the model needs as well as the PC's.
    Windows,
    LinuxShared,
    LinuxDedicated,
    Other,
}

impl System {
    /// The system RePixel was built for.
    pub(crate) fn here() -> Self {
        if cfg!(target_os = "macos") {
            Self::Mac
        } else if cfg!(windows) {
            Self::Windows
        } else if cfg!(target_os = "linux") {
            if repixel_upscale_diffusion::linux_shared_gpu() { Self::LinuxShared } else { Self::LinuxDedicated }
        } else {
            Self::Other
        }
    }

    pub(crate) fn prefers_gpu(self, available: bool) -> bool {
        available && matches!(self, Self::Mac | Self::LinuxShared)
    }

    pub(crate) fn dedicated(self) -> bool {
        matches!(self, Self::Windows | Self::LinuxDedicated)
    }
}

/// What a [`Large`] model is judged on: the system, its memory and, on a PC, its graphics card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Computer {
    pub system: System,
    pub buffer: Option<GpuBuffer>,
    /// The computer's memory; `None` where it cannot be read.
    pub memory: Option<u64>,
    /// On a PC, the graphics card the model would run on; `None` where none answers.
    pub card: Option<Card>,
    /// Whether the person accepted running the large models on that card at their own risk, its memory unread.
    pub card_accepted: bool,
}

impl Computer {
    /// This computer, with what was accepted in the models folder `models` where known. On PCs with dedicated memory the card
    /// is opened the first time, and read once.
    pub(crate) fn this_one(models: Option<&Path>) -> Self {
        #[cfg(debug_assertions)]
        if let Some(pretended) = Computer::pretended() {
            return pretended;
        }
        let system = System::here();
        let card = if system.dedicated() { card::this_card() } else { None };
        let card_accepted = match (&card, models) {
            (Some(Card { name, memory: None }), Some(models)) => card::accepted_card(models).as_deref() == Some(name.as_str()),
            _ => false,
        };
        Computer { system, buffer: repixel_upscale_diffusion::linux_buffer(), memory: computer_memory(), card, card_accepted }
    }

    /// In debug builds only, to see the interface as on another computer: `REPIXEL_PRETEND_PC_MEMORY=8` is a Windows PC with
    /// 8 GB of memory and a graphics card with 4 GB of its own. Release builds have no such switch.
    #[cfg(debug_assertions)]
    fn pretended() -> Option<Computer> {
        let gb: u64 = std::env::var("REPIXEL_PRETEND_PC_MEMORY").ok()?.trim().parse().ok()?;
        let card = Card { name: "A 4 GB graphics card".to_owned(), memory: Some(4 << 30) };
        Some(Computer { system: System::Windows, buffer: None, memory: Some(gb.checked_mul(1 << 30)?), card: Some(card), card_accepted: false })
    }

    /// The name of this PC's graphics card when its memory could not be read.
    pub(crate) fn unread_card(&self) -> Option<&str> {
        match &self.card {
            Some(Card { name, memory: None }) if self.system.dedicated() => Some(name),
            _ => None,
        }
    }
}

/// This computer's memory in bytes; `None` where it cannot be read.
pub fn computer_memory() -> Option<u64> {
    let mut system = sysinfo::System::new();
    system.refresh_memory_specifics(sysinfo::MemoryRefreshKind::nothing().with_ram());
    Some(system.total_memory()).filter(|bytes| *bytes > 0)
}

/// Bytes free on the disk holding `path` (or the nearest folder above it that exists); `None` where it cannot be read.
pub(crate) fn free_disk(path: &Path) -> Option<u64> {
    let existing = path.ancestors().find(|p| p.exists())?;
    fs4::available_space(existing).ok()
}

/// Gigabytes, one decimal, for a sentence.
fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

impl Large {
    /// Whether the model fits `computer`: offered there ([`Large::offered`]), a Mac's memory at least what the model
    /// needs, and `free` disk at least `writes` plus a margin. A sentence a person can act on when it does not.
    pub(crate) fn fits(self, computer: &Computer, free: Option<u64>, writes: u64) -> Result<(), String> {
        self.offered(computer)?;
        if computer.system == System::Mac
            && let Some(memory) = computer.memory.filter(|_| self.is_short_of_memory(computer))
        {
            let name = self.name();
            return Err(format!(
                "{name} needs a Mac with at least {} GB of memory; this one has {:.2} GiB.",
                self.memory(computer.system) >> 30,
                reported_gib(memory)
            ));
        }
        let needed = writes.saturating_add(DISK_MARGIN);
        if let Some(free) = free.filter(|f| *f < needed) {
            return Err(format!("Installing the model needs about {} free on the disk that holds the models; {} is free.", gb(needed), gb(free)));
        }
        Ok(())
    }

    /// Check both downloads and models copied from another computer.
    pub(crate) fn offered(self, computer: &Computer) -> Result<(), String> {
        let name = self.name();
        let side = match self {
            Self::FineDetail | Self::FineDetailLight => crate::FINE_DETAIL_TILE,
            Self::Dust => repixel_upscale_diffusion::KLEIN_TILE,
        };
        // Klein widens only 512 tokens at once. The decoder sets the larger limit for both models.
        if computer.buffer.is_some_and(|buffer| !buffer.fits_decoder(side)) {
            return Err(format!("{name} needs a larger GPU storage buffer than the current driver allows for a {side} × {side} tile."));
        }
        match computer.system {
            System::Mac => Ok(()),
            System::LinuxShared => {
                let minimum = self.memory(computer.system);
                if let Some(memory) = computer.memory.filter(|_| self.is_short_of_memory(computer)) {
                    return Err(format!(
                        "{name} needs at least {} GiB of reported system memory. This computer has {:.2} GiB.",
                        minimum >> 30,
                        reported_gib(memory)
                    ));
                }
                Ok(())
            }
            System::Other => Err(format!("{name} is unavailable on this operating system.")),
            System::Windows | System::LinuxDedicated => {
                // What is known to fall short first: no acceptance lifts it.
                let mut short = Vec::new();
                match &computer.card {
                    None => short.push("no graphics card answered".to_owned()),
                    Some(Card { name, memory: Some(m) }) if *m < CARD_MEMORY_SEEN => short.push(format!("{name} has {}", gb_memory(*m))),
                    Some(_) => {}
                }
                if let Some(m) = computer.memory.filter(|_| self.is_short_of_memory(computer)) {
                    short.push(format!("this PC has {:.2} GiB of memory", reported_gib(m)));
                }
                if !short.is_empty() {
                    return Err(format!(
                        "{name} needs a graphics card with at least {} GB of its own memory and at least {} GiB of reported system memory ({}).",
                        FINE_DETAIL_MIN_CARD_MEMORY >> 30,
                        self.memory(computer.system) >> 30,
                        short.join(", and ")
                    ));
                }
                match computer.unread_card() {
                    Some(card) if !computer.card_accepted => Err(format!(
                        "RePixel cannot read how much memory {card} has of its own (VRAM), and {name} needs at least {} GB of it. If \
                         the card has that much, the model can be installed and run anyway, at your own risk.",
                        FINE_DETAIL_MIN_CARD_MEMORY >> 30
                    )),
                    _ => Ok(()),
                }
            }
        }
    }

    /// The model's [`Room`] on `computer` for an install that writes `writes` bytes.
    pub(crate) fn room(self, computer: &Computer, free: Option<u64>, writes: u64) -> Room {
        let pc = computer.system.dedicated();
        let mut refusal = self.fits(computer, free, writes).err();
        let unread_card = match computer.unread_card() {
            None => None,
            Some(_) if computer.card_accepted => Some(UnreadCard::Accepted),
            // Offered only where accepting is all the install needs; otherwise what else stops it is said first.
            Some(_) => match self.fits(&Computer { card_accepted: true, ..computer.clone() }, free, writes) {
                Ok(()) => Some(UnreadCard::MayAccept),
                Err(other) => {
                    refusal = Some(other);
                    None
                }
            },
        };
        Room {
            disk: writes.saturating_add(DISK_MARGIN),
            disk_free: free,
            folder: None,
            memory: self.memory(computer.system),
            memory_here: computer.memory,
            short_of_memory: self.is_short_of_memory(computer),
            card_memory: pc.then_some(FINE_DETAIL_MIN_CARD_MEMORY),
            card_here: computer.card.clone().filter(|_| pc),
            unread_card,
            refusal,
        }
    }
}

pub(crate) fn fine_detail_run_fits(card: &str, available: Option<u64>) -> Result<(), String> {
    if let Some(free) = available.filter(|&b| b < CARD_MEMORY_SEEN) {
        return Err(format!(
            "Fine detail needs at least {} MiB of available graphics memory. {card} has {} MiB available. Close other programs using the graphics card and try again.",
            CARD_MEMORY_SEEN >> 20,
            free >> 20
        ));
    }
    Ok(())
}

/// Reported RAM in GiB, rounded down so a shortfall stays visible.
pub fn reported_gib(bytes: u64) -> f64 {
    ((u128::from(bytes) * 100) >> 30) as f64 / 100.0
}

/// Memory as it is sold: binary gigabytes, whole, to the nearest (Windows shows a 16 GB PC a little less).
fn gb_memory(bytes: u64) -> String {
    format!("{} GB", bytes.saturating_add(512 << 20) >> 30)
}

/// What installing a large model needs of this computer, and what it has, for a person to read before the download.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Room {
    /// The free disk the install needs, in bytes: what it writes, plus a margin.
    pub disk: u64,
    /// The free disk now on the disk that holds the models; `None` where it cannot be read.
    pub disk_free: Option<u64>,
    /// The models folder whose disk that is: the one models go into now; `None` where it is not known.
    pub folder: Option<PathBuf>,
    /// The memory the model needs, in bytes.
    pub memory: u64,
    /// This computer's memory; `None` where it cannot be read.
    pub memory_here: Option<u64>,
    /// Whether that is known to be less than the model needs: it cannot be installed here, whatever else is changed.
    pub short_of_memory: bool,
    /// On a PC, the memory of its own the graphics card needs, in bytes; `None` on a Mac, whose card shares the
    /// computer's memory.
    pub card_memory: Option<u64>,
    /// On a PC, the graphics card the model would run on, where one answered.
    pub card_here: Option<Card>,
    /// On a PC whose graphics card's memory could not be read: whether the person may accept that at their own risk
    /// (the only thing that stops the install), or already has.
    pub unread_card: Option<UnreadCard>,
    /// Why it cannot be installed here, when it cannot.
    pub refusal: Option<String>,
}

/// A PC whose graphics card's memory could not be read, so nothing shows the card has enough for a large model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnreadCard {
    /// Refused for that alone: the person may say the card has at least [`FINE_DETAIL_MIN_CARD_MEMORY`] of its own and
    /// install and run the large models anyway, at their own risk ([`crate::Inference::accept_unread_card`]).
    MayAccept,
    /// The person accepted it: the large models install and run on this card at their own risk.
    Accepted,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mac(memory: Option<u64>) -> Computer {
        Computer { system: System::Mac, buffer: None, memory, card: None, card_accepted: false }
    }

    fn pc(memory: Option<u64>, card: Option<(&str, Option<u64>)>) -> Computer {
        let card = card.map(|(name, memory)| Card { name: name.to_owned(), memory });
        Computer { system: System::Windows, buffer: None, memory, card, card_accepted: false }
    }

    #[test]
    fn general_and_art_prefer_a_working_shared_gpu() {
        for system in [System::Mac, System::LinuxShared] {
            assert!(system.prefers_gpu(true));
            assert!(!system.prefers_gpu(false));
        }
        for system in [System::LinuxDedicated, System::Windows, System::Other] {
            assert!(!system.prefers_gpu(true));
        }
    }

    #[test]
    fn klein_accepts_buffers_that_fit_its_decoder_with_batched_inference() {
        let linux = Computer { system: System::LinuxShared, ..mac(Some(FINE_DETAIL_MIN_MEMORY)) };
        for (half, minimum) in [(true, 288 << 20), (false, 576 << 20)] {
            for bytes in [320 << 20, minimum - 1, minimum, minimum + 1] {
                let computer = Computer { buffer: Some(GpuBuffer { bytes, half }), ..linux.clone() };
                assert_eq!(Large::Dust.offered(&computer).is_ok(), bytes >= minimum);
                assert_eq!(Large::Dust.room(&computer, Some(u64::MAX), 0).refusal.is_none(), bytes >= minimum);
                assert!(Large::FineDetail.offered(&computer).is_err());
            }
        }
    }

    #[test]
    fn integrated_linux_allows_fine_detail_with_reserved_memory_and_checks_disk() {
        let linux = Computer { system: System::LinuxShared, buffer: None, memory: Some((15 << 30) + (256 << 20)), card: None, card_accepted: false };
        let model = Large::FineDetail;
        let room = model.room(&linux, Some(u64::MAX), 0);
        assert!(room.refusal.is_none() && room.memory_here.is_some_and(|here| here >= room.memory));
        assert!(model.offered(&linux).is_ok());
        assert!(model.fits(&linux, Some(0), 0).is_err());
        assert!(Large::Dust.offered(&linux).is_ok());
        let small = Computer { buffer: Some(GpuBuffer { bytes: 64 << 20, half: true }), ..linux.clone() };
        assert!(model.offered(&small).is_err() && Large::Dust.offered(&small).is_err());
        let medium = Computer { buffer: Some(GpuBuffer { bytes: 576 << 20, half: false }), ..linux.clone() };
        assert!(model.offered(&medium).is_err() && Large::Dust.offered(&medium).is_ok());
        let missing = Computer { system: System::LinuxDedicated, ..linux.clone() };
        for large in [Large::Dust, model] {
            assert!(large.room(&missing, Some(u64::MAX), 0).refusal.is_some());
            let dedicated = Computer { system: System::LinuxDedicated, ..pc(linux.memory, Some(("GPU", Some(4 << 30)))) };
            assert!(large.offered(&dedicated).is_ok());
            let unknown = Computer { system: System::LinuxDedicated, ..pc(linux.memory, Some(("GPU", None))) };
            assert_eq!(large.room(&unknown, None, 0).unread_card, Some(UnreadCard::MayAccept));
            let short = Computer { memory: Some(room.memory - (256 << 20)), ..unknown };
            let blocked = large.room(&short, None, 0);
            assert!(blocked.short_of_memory && blocked.refusal.is_some_and(|why| why.contains("14.75")) && blocked.unread_card.is_none());
        }
        for delta in [0, 1] {
            assert!(model.offered(&Computer { memory: Some(room.memory + delta), ..linux.clone() }).is_ok());
        }
        let short = Computer { memory: Some(room.memory - 1), ..linux };
        assert!(model.offered(&short).unwrap_err().contains("14.99"));
        assert!(model.offered(&short).is_err());
        assert!(model.room(&short, Some(u64::MAX), 0).refusal.is_some());
    }

    #[test]
    fn too_little_memory_or_disk_is_refused_and_unknowns_are_not() {
        let enough = Some(FINE_DETAIL_MIN_MEMORY);
        assert!(Large::FineDetail.fits(&mac(enough), Some(20_000_000_000), 12_000_000_000).is_ok());
        assert!(Large::FineDetail.fits(&mac(Some(FINE_DETAIL_MIN_MEMORY / 2)), Some(u64::MAX), 0).is_err(), "an 8 GB Mac");
        let short = mac(Some(FINE_DETAIL_MIN_MEMORY - 1));
        assert!(Large::FineDetail.fits(&short, Some(u64::MAX), 0).unwrap_err().contains("15.99"));
        assert!(Large::FineDetail.fits(&mac(enough), Some(12_000_000_000), 12_000_000_000).is_err(), "no margin left");
        assert!(Large::FineDetail.fits(&mac(None), None, u64::MAX).is_ok(), "what cannot be read refuses nothing");
        let other = Computer { system: System::Other, buffer: None, memory: enough, card: None, card_accepted: false };
        assert!(Large::FineDetail.room(&other, Some(u64::MAX), 0).refusal.is_some(), "unsupported system");
        let short = Large::FineDetail.room(&mac(enough), Some(12_000_000_000), 12_000_000_000);
        assert!(short.refusal.is_some() && short.disk > 12_000_000_000, "the room reports the refusal and the margin it needs");
        assert!(short.card_memory.is_none() && short.card_here.is_none(), "a Mac's card shares its memory");
    }

    #[test]
    fn windows_reports_the_same_memory_threshold_it_enforces() {
        for model in [Large::FineDetail, Large::FineDetailLight, Large::Dust] {
            let minimum = model.memory(System::Windows);
            for bytes in [minimum - 1, minimum, minimum + 1, minimum + (256 << 20)] {
                let computer = pc(Some(bytes), Some(("GPU", Some(4 << 30))));
                let room = model.room(&computer, Some(u64::MAX), 0);
                assert_eq!(room.short_of_memory, bytes < room.memory);
                assert_eq!(room.refusal.is_some(), bytes < minimum);
                assert_eq!(model.offered(&computer).is_err(), room.short_of_memory);
            }
        }
    }

    #[test]
    fn a_pc_needs_its_card_and_its_memory_and_says_which_is_missing() {
        let card = |gb: u64| Some(("Some GPU", Some(gb << 30)));
        let seen_16 = Some((16 << 30) - (300 << 20));
        assert!(Large::FineDetail.fits(&pc(seen_16, card(8)), Some(u64::MAX), 0).is_ok(), "a 16 GB PC as Windows shows it, an 8 GB card");
        assert!(Large::FineDetail.offered(&pc(None, card(12))).is_ok(), "the PC's memory unread refuses nothing");
        assert!(Large::FineDetail.offered(&pc(seen_16, card(4))).is_ok(), "a 4 GB card");
        let small_card = Large::FineDetail.offered(&pc(seen_16, card(3))).err().unwrap_or_default();
        assert!(small_card.contains("Some GPU") && !small_card.contains("this PC"), "{small_card}");
        let small_pc = Large::FineDetail.offered(&pc(Some(8 << 30), card(8))).err().unwrap_or_default();
        assert!(small_pc.contains("this PC") && !small_pc.contains("Some GPU"), "{small_pc}");
        let both = Large::FineDetail.offered(&pc(Some(8 << 30), card(2))).err().unwrap_or_default();
        assert!(both.contains("this PC") && both.contains("Some GPU"), "{both}");
        assert!(Large::FineDetail.offered(&pc(seen_16, None)).is_err(), "no card");
        let room = Large::FineDetail.room(&pc(seen_16, card(8)), Some(1), 12_000_000_000);
        assert!(room.refusal.is_some() && room.card_memory.is_some() && room.card_here.is_some(), "the disk is still checked, and the card shown");
        assert!(room.unread_card.is_none(), "a card whose memory is read is never offered at the person's own risk");
        assert!(Large::FineDetail.room(&pc(seen_16, card(3)), Some(u64::MAX), 0).unread_card.is_none(), "too small, read: refused outright");
    }

    #[test]
    fn only_probe_when_the_gpu_can_change_the_recommendation() {
        use FineDetailVersion::{Full, Light};

        let low = Large::FineDetailLight.memory(System::LinuxDedicated);
        let high = Large::FineDetail.memory(System::LinuxDedicated);
        for (memory, expected, should_probe) in [
            (None, Full, false),
            (Some(low - 1), Full, false),
            (Some(low), Light, true),
            (Some(low + 1), Light, true),
            (Some(high - 1), Light, true),
            (Some(high), Full, false),
            (Some(high + 1), Full, false),
        ] {
            let mut probed = false;
            let shared = recommended(memory, || {
                probed = true;
                System::LinuxShared
            });
            let dedicated = recommended(memory, || System::LinuxDedicated);
            assert_eq!(shared, Full, "{memory:?}");
            assert_eq!(dedicated, expected, "{memory:?}");
            assert_eq!(probed, should_probe, "{memory:?}");
        }
    }

    /// An 8 GB PC runs the light version and not the full one, and is recommended it; with less neither runs, and what the
    /// graphics card needs is the same for both. A Mac needs as much memory for either.
    #[test]
    fn a_pc_with_less_memory_is_offered_the_light_version() {
        let card = Some(("Some GPU", Some(8 << 30)));
        let shows = |gb: u64| Some((gb << 30) - (300 << 20));
        let light = Large::FineDetailLight;
        let linux = Computer { system: System::LinuxDedicated, ..pc(shows(8), card) };
        assert!(light.offered(&linux).is_ok());
        assert_eq!(recommended(linux.memory, || linux.system), FineDetailVersion::Light);
        assert!(light.offered(&Computer { system: System::LinuxShared, card: None, ..linux }).is_err());
        assert!(light.offered(&pc(shows(8), card)).is_ok() && Large::FineDetail.offered(&pc(shows(8), card)).is_err());
        assert_eq!(recommended(shows(8), || System::Windows), FineDetailVersion::Light);
        assert_eq!(recommended(shows(16), || System::Windows), FineDetailVersion::Full);
        assert_eq!(recommended(None, || System::Windows), FineDetailVersion::Full, "memory that cannot be read rules nothing out");
        assert!(light.offered(&pc(shows(4), card)).is_err(), "too little for either");
        let small_card = light.room(&pc(shows(8), Some(("Some GPU", Some(2 << 30)))), None, 0);
        assert!(small_card.refusal.is_some() && !small_card.short_of_memory, "its card is what is too small");
        assert!(light.fits(&mac(Some(8 << 30)), None, 0).is_err() && light.fits(&mac(Some(16 << 30)), None, 0).is_ok());
    }

    #[test]
    fn a_card_whose_memory_cannot_be_read_is_refused_unless_the_person_accepts_it() {
        let seen_16 = Some((16 << 30) - (300 << 20));
        let unread = pc(seen_16, Some(("Some GPU", None)));
        let room = Large::FineDetail.room(&unread, Some(u64::MAX), 0);
        let refusal = room.refusal.unwrap_or_default();
        assert!(refusal.contains("Some GPU") && refusal.contains(&format!("{} GB", FINE_DETAIL_MIN_CARD_MEMORY >> 30)), "says what it needs: {refusal}");
        assert_eq!(room.unread_card, Some(UnreadCard::MayAccept));
        let accepted = Computer { card_accepted: true, ..unread.clone() };
        assert!(Large::FineDetail.offered(&accepted).is_ok(), "accepted, it runs");
        let room = Large::FineDetail.room(&accepted, Some(u64::MAX), 0);
        assert!(room.refusal.is_none() && room.unread_card == Some(UnreadCard::Accepted));
        // Where something else stops it, that is said and accepting is not offered: it would not be enough.
        let small_pc = Large::FineDetail.room(&pc(Some(8 << 30), Some(("Some GPU", None))), Some(u64::MAX), 0);
        assert!(small_pc.refusal.is_some_and(|r| r.contains("this PC")) && small_pc.unread_card.is_none());
        let no_disk = Large::FineDetail.room(&unread, Some(1), 12_000_000_000);
        assert!(no_disk.refusal.is_some_and(|r| r.contains("free")) && no_disk.unread_card.is_none());
    }

    #[test]
    fn this_computers_figures_are_read() {
        assert!(computer_memory().is_some_and(|m| m > 1 << 30));
        assert!(free_disk(&std::env::temp_dir().join("a/folder/not/made/yet")).is_some());
    }

    #[test]
    fn dedicated_memory_is_checked_again_before_a_run() {
        assert!(fine_detail_run_fits("GPU", None).is_ok());
        assert!(fine_detail_run_fits("GPU", Some(CARD_MEMORY_SEEN)).is_ok());
        assert!(fine_detail_run_fits("GPU", Some(CARD_MEMORY_SEEN - 1)).is_err());
    }
}
