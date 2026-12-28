//! Shared Burn device selection for RePixel's inference engines.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use burn::prelude::Device as BurnDevice;
use burn::tensor::wgpu::wgpu::{Adapter, AdapterInfo, Backends, DeviceType, Instance, InstanceDescriptor};
use burn::tensor::{Tensor as BurnTensor, TensorData};
use cubecl_environment::stream::StreamId;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};

// Only the experimental Apple path can opt into a driver without a Vulkan conformance report.
static APPLE_VULKAN: LazyLock<Option<(BurnDevice, AdapterInfo, u64)>> = LazyLock::new(|| {
    if !cfg!(all(target_os = "linux", target_arch = "aarch64")) || std::env::var("REPIXEL_APPLE_VULKAN").as_deref() != Ok("1") {
        return None;
    }
    std::panic::catch_unwind(|| {
        use burn::tensor::wgpu::{
            MemoryConfiguration, WgpuSetup,
            wgpu::{DeviceDescriptor, Features, InstanceFlags, MemoryHints},
        };
        let mut desc = InstanceDescriptor::new_without_display_handle();
        desc.backends = Backends::VULKAN;
        desc.flags |= InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER;
        let instance = Instance::new(desc);
        let adapter = burn::tensor::try_read_sync(instance.enumerate_adapters(Backends::VULKAN))?.into_iter().find(|adapter| {
            let info = adapter.get_info();
            info.device_type == DeviceType::IntegratedGpu && info.name.starts_with("Apple M")
        })?;
        let info = adapter.get_info();
        // CubeCL sizes both buffers in its bandwidth probe from this limit. The widest FP16 decoder layer needs 512 MiB.
        let mut limits = adapter.limits();
        if adapter.features().contains(Features::SHADER_F16) {
            limits.max_storage_buffer_binding_size = limits.max_storage_buffer_binding_size.min(512 << 20);
        }
        let limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let descriptor = DeviceDescriptor {
            required_limits: limits,
            required_features: adapter.features() - Features::all_experimental_mask(),
            memory_hints: MemoryHints::MemoryUsage,
            ..Default::default()
        };
        let (device, queue) = burn::tensor::try_read_sync(adapter.request_device(&descriptor))?.ok()?;
        let setup = WgpuSetup { instance, adapter, device, queue, backend: info.backend };
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            use burn::cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, autotune::BenchConfig};

            // CubeCL tunes once per process. Keep user settings and leave an active runtime alone.
            let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
            let bench = &mut config.autotune.bench;
            let default = BenchConfig::default();
            if bench.adaptive && bench.samples() == default.samples() && bench.short_circuit_samples == default.short_circuit_samples {
                bench.min_samples = 1;
                bench.max_samples = 2;
                bench.short_circuit_samples = 1;
                CubeClRuntimeConfig::try_set(config);
            }
        }
        let burn = BurnDevice::wgpu_options().tasks_max(2).memory_config(MemoryConfiguration::ExclusivePages).setup(setup).init().ok()?;
        Some((burn, info, limit))
    })
    .ok()
    .flatten()
});

/// Device shared by the standard and diffusion runners.
pub fn device() -> BurnDevice {
    APPLE_VULKAN.as_ref().map(|(device, _, _)| device.clone()).unwrap_or_default()
}

/// Whether the requested Apple Vulkan device initialized successfully.
pub fn apple_vulkan() -> bool {
    APPLE_VULKAN.is_some()
}

/// The selected Vulkan adapter and its largest usable storage binding, in bytes.
pub fn apple_adapter() -> Option<(&'static AdapterInfo, u64)> {
    APPLE_VULKAN.as_ref().map(|(_, info, limit)| (info, *limit))
}

// CubeCL keeps each thread's memory pool. Use one long-lived stream for all probes.
static PROBE_STREAM: LazyLock<StreamId> = LazyLock::new(StreamId::allocate);
static ANSWERED: AtomicBool = AtomicBool::new(false);

/// Distinguish a lost card from one that never answered.
pub fn previously_answered() -> bool {
    ANSWERED.load(Ordering::Relaxed)
}

fn guarded<T>(work: impl FnOnce() -> T) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).ok()
}

/// Whether Burn's graphics card answers one small calculation now. A computer without a usable card panics on the
/// first operation rather than at start-up, so one is tried, guarded.
pub fn graphics_card_answers() -> bool {
    let answers = PROBE_STREAM
        .executes(|| {
            guarded(|| {
                let device = device();
                let probe = BurnTensor::<1>::from_data(TensorData::new(vec![1.0f32, 2.0], [2]), &device);
                probe.sum().try_into_data().ok().and_then(|data| data.try_into_vec::<f32>().ok()).and_then(|v| v.first().copied()) == Some(3.0)
            })
        })
        .unwrap_or(false);
    ANSWERED.fetch_or(answers, Ordering::Relaxed);
    answers
}

/// The graphics card this model's Burn work runs on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphicsCard {
    /// The card as it names itself ("NVIDIA GeForce RTX 3070").
    pub name: String,
    /// Its PCI vendor and device ids, where its graphics route reports them.
    pub pci: Option<(u32, u32)>,
    /// Its PCI address, `domain:bus:device.function` (`0000:01:00.0`), where its graphics route reports it (Vulkan).
    pub address: Option<String>,
}

/// The graphics card Burn's work runs on here, or `None` where no card answers (no card, or only a software one).
/// Opens the card, as [`graphics_card_answers`] does.
pub fn graphics_card() -> Option<GraphicsCard> {
    PROBE_STREAM
        .executes(|| {
            guarded(|| {
                let identity = device().identity()?;
                let vendor = identity.physical.as_ref()?.vendor.map(|v| v.id());
                // cubecl names a wgpu card's measurements by its PCI ids; the vendor must agree with the one it reports.
                let pci = pci_ids(&identity.fingerprint).filter(|(v, _)| vendor == Some(*v));
                let address = identity.physical.as_ref()?.pci_address.map(|a| a.to_string());
                Some(GraphicsCard { name: identity.name, pci, address })
            })
        })
        .flatten()
}

fn buffer_limit(adapter: &Adapter) -> u64 {
    let limits = adapter.limits();
    limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
}

/// Match the adapter Burn actually uses. Enumeration order can differ on multi-GPU systems.
fn linux_gpu() -> Option<&'static (AdapterInfo, u64)> {
    static ADAPTER: LazyLock<Option<(AdapterInfo, u64)>> = LazyLock::new(|| {
        guarded(|| {
            if let Some((info, limit)) = apple_adapter() {
                return graphics_card_answers().then(|| (info.clone(), limit));
            }
            let card = graphics_card()?;
            let mut descriptor = InstanceDescriptor::new_without_display_handle();
            let backends = Backends::VULKAN | Backends::GL;
            descriptor.backends = backends;
            let instance = Instance::new(descriptor);
            let adapters = burn::tensor::try_read_sync(instance.enumerate_adapters(backends))?;
            let mut matching = adapters.iter().map(|a| (a.get_info(), buffer_limit(a))).filter(|(a, _)| {
                a.name == card.name
                    && card.pci.is_none_or(|id| id == (a.vendor, a.device))
                    && matches!(a.device_type, DeviceType::IntegratedGpu | DeviceType::DiscreteGpu)
            });
            let (mut info, mut limit) = matching.next()?;
            for (other, other_limit) in matching {
                limit = limit.min(other_limit);
                if other.device_type != info.device_type {
                    return None;
                }
                if info.device_pci_bus_id != other.device_pci_bus_id {
                    info.device_pci_bus_id.clear();
                }
            }
            if !graphics_card_answers() {
                return None;
            }
            Some((info, limit))
        })
        .flatten()
    });
    if cfg!(target_os = "linux") { ADAPTER.as_ref() } else { None }
}

/// The hardware adapter selected by Burn on Linux.
pub fn linux_adapter() -> Option<&'static AdapterInfo> {
    linux_gpu().map(|(info, _)| info)
}

/// The PCI vendor and device ids in cubecl's fingerprint of a wgpu card, `spirv_{vendor}_{device}` in decimal.
fn pci_ids(fingerprint: &str) -> Option<(u32, u32)> {
    let mut ids = fingerprint.strip_prefix("spirv_")?.split('_').map(str::parse::<u32>);
    match (ids.next(), ids.next(), ids.next()) {
        (Some(Ok(vendor)), Some(Ok(device)), None) => Some((vendor, device)),
        _ => None,
    }
}

/// Largest storage binding on the active Linux adapter, in bytes.
pub fn linux_buffer_bytes() -> Option<u64> {
    linux_gpu().map(|(_, limit)| *limit)
}
