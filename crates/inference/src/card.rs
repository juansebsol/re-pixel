//! The graphics card Fine detail runs on and, on a PC, how much memory of its own it has. On Windows: the figure its
//! display driver records in the registry (`HardwareInformation.qwMemorySize`, 64-bit; the older 32-bit figure stops at
//! 4 GB), in the driver entry whose hardware id names the card's PCI vendor and device, whoever makes the card. On
//! Linux, by the card's PCI address: the figure its driver publishes in sysfs (`mem_info_vram_total`, AMD's driver),
//! or for an NVIDIA card, whose driver publishes none there, the figure `nvidia-smi` (which comes with that driver)
//! gives.

use std::path::Path;
use std::sync::OnceLock;

/// The graphics card Burn's work runs on here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card {
    /// The card as it names itself ("NVIDIA GeForce RTX 3070").
    pub name: String,
    /// Its own memory in bytes; `None` where it cannot be read.
    pub memory: Option<u64>,
}

/// This computer's graphics card, read once: `None` where none answers. Opens the card the first time.
pub(crate) fn this_card() -> Option<Card> {
    static CARD: OnceLock<Option<Card>> = OnceLock::new();
    CARD.get_or_init(|| {
        let card = graphics_card()?;
        let memory = card_memory(&card);
        Some(Card { name: card.name, memory })
    })
    .clone()
}

/// The graphics card Burn's work runs on, as its graphics route reports it, read once.
fn graphics_card() -> Option<repixel_upscale_diffusion::GraphicsCard> {
    static CARD: OnceLock<Option<repixel_upscale_diffusion::GraphicsCard>> = OnceLock::new();
    CARD.get_or_init(|| {
        log::info!("opening the graphics card for the models");
        if cfg!(target_os = "linux") {
            let adapter = repixel_upscale_diffusion::linux_adapter()?;
            let address = repixel_upscale_diffusion::graphics_card()
                .and_then(|card| card.address)
                .or_else(|| (!adapter.device_pci_bus_id.is_empty()).then(|| adapter.device_pci_bus_id.clone()));
            return Some(repixel_upscale_diffusion::GraphicsCard { name: adapter.name.clone(), pci: Some((adapter.vendor, adapter.device)), address });
        }
        repixel_upscale_diffusion::graphics_card()
    })
    .clone()
}

/// How much of this computer's graphics card the fine-detail model could have now, in bytes: what is free on it plus
/// what this RePixel already holds there (a model loaded by an earlier run). `None` where it cannot be read: off Linux,
/// and on a Linux card whose driver reports neither in sysfs nor through `nvidia-smi`. Read afresh each time.
#[cfg(target_os = "linux")]
pub(crate) fn available_now() -> Option<u64> {
    let card = graphics_card()?;
    let address = card.address.as_deref().filter(|a| is_pci_address(a))?;
    let sysfs = |name: &str| std::fs::read_to_string(format!("/sys/bus/pci/devices/{address}/{name}")).ok();
    if let (Some(total), Some(used)) = (sysfs("mem_info_vram_total"), sysfs("mem_info_vram_used")) {
        // AMD's driver: the card's own figures, and this process's from its open handles on the card.
        let free = sysfs_bytes(&total)?.checked_sub(used.trim().parse::<u64>().ok()?)?;
        let handles = std::fs::read_dir("/proc/self/fdinfo").ok()?;
        let texts = handles.map(|entry| std::fs::read_to_string(entry?.path()));
        return free.checked_add(fdinfo_vram(texts, address)?);
    }
    match card.pci {
        Some((NVIDIA, _)) => nvidia_available(&nvidia_smi(&["-q", "-x"], address)?, std::process::id()),
        _ => None,
    }
}

/// Off Linux nothing is read: on Windows the driver lends the PC's memory to a full card, and a Mac's card shares it.
#[cfg(not(target_os = "linux"))]
pub(crate) fn available_now() -> Option<u64> {
    None
}

/// The file, beside the fine-detail model's files, that names the graphics card a person chose to run Fine detail on
/// at their own risk although its memory could not be read: the card's name, on one line.
const ACCEPTED_CARD_FILE: &str = "fine-detail-unread-card-accepted.txt";

/// The card a person accepted at their own risk, in the models folder `models`; `None` when none was.
pub(crate) fn accepted_card(models: &Path) -> Option<String> {
    let text = std::fs::read_to_string(models.join(crate::WEIGHTS_FOLDER).join(ACCEPTED_CARD_FILE)).ok()?;
    Some(text.trim().to_owned()).filter(|name| !name.is_empty())
}

/// Records `card` as accepted at the person's own risk in the models folder `models`, or (`None`) forgets it.
pub(crate) fn set_accepted_card(models: &Path, card: Option<&str>) -> std::io::Result<()> {
    let folder = models.join(crate::WEIGHTS_FOLDER);
    let file = folder.join(ACCEPTED_CARD_FILE);
    match card {
        Some(name) => {
            std::fs::create_dir_all(&folder)?;
            std::fs::write(file, format!("{name}\n"))
        }
        None => match std::fs::remove_file(file) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            other => other,
        },
    }
}

/// On Windows, the memory the card's display driver records.
#[cfg(windows)]
fn card_memory(card: &repixel_upscale_diffusion::GraphicsCard) -> Option<u64> {
    card.pci.and_then(|(vendor, device)| driver_memory(vendor, device))
}

/// On Linux, the memory the card's driver publishes for its PCI address: in sysfs where the driver puts it there, else
/// for an NVIDIA card from `nvidia-smi`. `None` where neither answers (the person may then accept the card at their
/// own risk, as on Windows).
#[cfg(target_os = "linux")]
fn card_memory(card: &repixel_upscale_diffusion::GraphicsCard) -> Option<u64> {
    let address = card.address.as_deref().filter(|a| is_pci_address(a))?;
    let sysfs = std::fs::read_to_string(format!("/sys/bus/pci/devices/{address}/mem_info_vram_total")).ok();
    sysfs.as_deref().and_then(sysfs_bytes).or_else(|| match card.pci {
        Some((NVIDIA, _)) => nvidia_smi_memory(address),
        _ => None,
    })
}

/// NVIDIA's PCI vendor id.
#[cfg(target_os = "linux")]
const NVIDIA: u32 = 0x10de;

/// The card's memory as `nvidia-smi` reports it for the card at `address`, in bytes.
#[cfg(target_os = "linux")]
fn nvidia_smi_memory(address: &str) -> Option<u64> {
    nvidia_smi(&["--query-gpu=memory.total", "--format=csv,noheader,nounits"], address).as_deref().and_then(nvidia_smi_bytes)
}

/// A stalled driver must not hold up a job. Missing tools and timeouts both mean unknown memory.
#[cfg(target_os = "linux")]
fn nvidia_smi(query: &[&str], address: &str) -> Option<String> {
    use std::process::{Command, Stdio};
    let output = Command::new("timeout")
        .args(["-s", "KILL", "2", "nvidia-smi"])
        .args(query)
        .args(["-i", address])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    String::from_utf8(output.stdout).ok()
}

/// The single-card XML report includes graphics-only Vulkan clients that the compute query omits.
#[cfg(any(target_os = "linux", test))]
fn nvidia_available(report: &str, pid: u32) -> Option<u64> {
    fn field<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
        Some(text.split_once(&format!("<{tag}>"))?.1.split_once(&format!("</{tag}>"))?.0.trim())
    }
    let bytes = |text: &str| nvidia_smi_mib(text.strip_suffix(" MiB")?);
    let free = bytes(field(field(report, "fb_memory_usage")?, "free")?)?;
    let mut processes = field(report, "processes")?;
    let mut available = free;
    while !processes.is_empty() {
        let (process, rest) = processes.strip_prefix("<process_info>")?.split_once("</process_info>")?;
        if field(process, "pid")?.parse::<u32>().ok()? == pid {
            available = available.checked_add(bytes(field(process, "used_memory")?)?)?;
        }
        processes = rest.trim_start();
    }
    Some(available)
}

/// What this process holds of the card at `address`, in bytes, from the texts of its `/proc/self/fdinfo` entries: the
/// resident VRAM of each DRM client on that card (`drm-pdev`), once per client (`drm-client-id`), however many
/// handles it has open. An incomplete scan could undercount reusable memory.
#[cfg(any(target_os = "linux", test))]
fn fdinfo_vram(texts: impl IntoIterator<Item = std::io::Result<String>>, address: &str) -> Option<u64> {
    let mut clients = std::collections::BTreeMap::new();
    for text in texts {
        let text = text.ok()?;
        let field = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':').map(str::trim));
        match field("drm-pdev").filter(|id| is_pci_address(id)) {
            Some(id) if !id.eq_ignore_ascii_case(address) => continue,
            Some(_) => {}
            None => match field("drm-driver") {
                Some("amdgpu") => return None,
                None if field("drm-client-id").is_some() => return None,
                _ => continue,
            },
        }
        let client = field("drm-client-id")?.parse::<u64>().ok()?;
        let vram = field("drm-resident-vram").or_else(|| field("drm-memory-vram"))?;
        let mut parts = vram.split_whitespace();
        let amount = parts.next()?.parse::<u64>().ok()?;
        let unit = match (parts.next(), parts.next()) {
            (None, None) => 1,
            (Some("KiB"), None) => 1 << 10,
            (Some("MiB"), None) => 1 << 20,
            _ => return None,
        };
        clients.insert(client, amount.checked_mul(unit)?);
    }
    clients.into_values().try_fold(0u64, u64::checked_add)
}

/// Whether `text` is a PCI address as `domain:bus:device.function` (`0000:01:00.0`), and nothing else, before it is
/// put in a path or handed to a program.
#[cfg(any(target_os = "linux", test))]
fn is_pci_address(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 12
        && bytes.iter().enumerate().all(|(i, b)| match i {
            4 | 7 => *b == b':',
            10 => *b == b'.',
            11 => matches!(*b, b'0'..=b'7'),
            _ => b.is_ascii_hexdigit(),
        })
}

/// A sysfs memory figure: bytes, in decimal, on one line. A zero is no figure.
#[cfg(any(target_os = "linux", test))]
fn sysfs_bytes(text: &str) -> Option<u64> {
    text.trim().parse::<u64>().ok().filter(|b| *b > 0)
}

/// `nvidia-smi`'s `memory.total` without units: mebibytes, in decimal, one card's line. A zero is no figure.
#[cfg(any(target_os = "linux", test))]
fn nvidia_smi_bytes(text: &str) -> Option<u64> {
    nvidia_smi_mib(text).filter(|b| *b > 0)
}

/// One card's figure in `nvidia-smi`'s mebibytes without units (`memory.free`, which can be zero), in bytes.
#[cfg(any(target_os = "linux", test))]
fn nvidia_smi_mib(text: &str) -> Option<u64> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let (Some(line), None) = (lines.next(), lines.next()) else { return None };
    line.parse::<u64>().ok().and_then(|m| m.checked_mul(1 << 20))
}

/// Elsewhere nothing is read: a Mac's memory is its card's.
#[cfg(not(any(windows, target_os = "linux")))]
fn card_memory(_card: &repixel_upscale_diffusion::GraphicsCard) -> Option<u64> {
    None
}

/// The display drivers' entries in the registry: one subkey per adapter the computer has had.
#[cfg(windows)]
const DISPLAY_CLASS: &str = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}";

/// The memory the display driver records for the card with these PCI ids.
#[cfg(windows)]
fn driver_memory(vendor: u32, device: u32) -> Option<u64> {
    use winreg::RegKey;
    use winreg::enums::{HKEY_LOCAL_MACHINE, REG_BINARY, REG_QWORD};
    let class = RegKey::predef(HKEY_LOCAL_MACHINE).open_subkey(DISPLAY_CLASS).ok()?;
    let entries: Vec<(String, Option<u64>)> = class
        .enum_keys()
        .filter_map(Result::ok)
        .filter_map(|name| {
            // Some subkeys ("Properties") cannot be opened; they are no adapter.
            let key = class.open_subkey(name).ok()?;
            let id: String = key.get_value("MatchingDeviceId").ok()?;
            let size = key
                .get_raw_value("HardwareInformation.qwMemorySize")
                .ok()
                .filter(|v| v.vtype == REG_QWORD || v.vtype == REG_BINARY)
                .and_then(|v| <[u8; 8]>::try_from(v.bytes.as_slice()).ok())
                .map(u64::from_le_bytes);
            Some((id, size))
        })
        .collect();
    memory_of(entries, vendor, device)
}

/// The memory of the card with these PCI ids among driver entries (hardware id, recorded memory): the smallest any
/// entry for it records, since an entry left by an earlier card of the same make can stay. `None` when none does.
#[cfg(any(windows, test))]
fn memory_of(entries: impl IntoIterator<Item = (String, Option<u64>)>, vendor: u32, device: u32) -> Option<u64> {
    entries.into_iter().filter(|(id, _)| pci_ids(id) == Some((vendor, device))).filter_map(|(_, size)| size).filter(|s| *s > 0).min()
}

/// The PCI vendor and device ids in a driver's hardware id (`PCI\VEN_10DE&DEV_2484`, maybe with more parts).
#[cfg(any(windows, test))]
fn pci_ids(hardware_id: &str) -> Option<(u32, u32)> {
    let id = hardware_id.to_ascii_lowercase();
    let (mut vendor, mut device) = (None, None);
    for part in id.strip_prefix(r"pci\")?.split('&') {
        if let Some(v) = part.strip_prefix("ven_") {
            vendor = u32::from_str_radix(v, 16).ok();
        } else if let Some(d) = part.strip_prefix("dev_") {
            device = u32::from_str_radix(d, 16).ok();
        }
    }
    Some((vendor?, device?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cards_own_entry_gives_its_memory_whoever_makes_it() {
        let gb = |n: u64| Some(n << 30);
        let entries = || {
            vec![
                (r"pci\ven_10de&dev_2484".to_owned(), gb(8)),
                (r"PCI\VEN_1002&DEV_73BF&REV_C1".to_owned(), gb(16)),
                (r"root\parsecvirtualdisplay".to_owned(), None),
                (r"pci\cc_0300".to_owned(), gb(1)),
            ]
        };
        assert_eq!(memory_of(entries(), 0x10de, 0x2484), gb(8));
        assert_eq!(memory_of(entries(), 0x1002, 0x73bf), gb(16), "another maker, upper case, more parts");
        assert_eq!(memory_of(entries(), 0x8086, 0x56a0), None, "a card with no entry is not given another's memory");
        let mut stale = entries();
        stale.push((r"pci\ven_10de&dev_2484".to_owned(), gb(6)));
        stale.push((r"pci\ven_10de&dev_2484".to_owned(), None));
        assert_eq!(memory_of(stale, 0x10de, 0x2484), gb(6), "of two entries for one make, the smaller");
        assert_eq!(memory_of(vec![(r"pci\ven_10de&dev_24840".to_owned(), gb(8))], 0x10de, 0x2484), None, "ids are compared whole");
    }

    #[test]
    fn linux_card_memory_figures_are_read_and_anything_else_is_not() {
        assert_eq!(sysfs_bytes("2147483648\n"), Some(2 << 30), "AMD's sysfs figure, in bytes");
        assert_eq!(nvidia_smi_bytes("24576\n"), Some(24 << 30), "nvidia-smi's, in mebibytes");
        for junk in ["", "0", "[N/A]", "24576 MiB", "-1"] {
            assert_eq!(sysfs_bytes(junk), None, "{junk:?}");
            assert_eq!(nvidia_smi_bytes(junk), None, "{junk:?}");
        }
        assert_eq!(nvidia_smi_bytes("24576\n12288\n"), None, "two cards' figures are not one card's");
        assert!(is_pci_address("0000:01:00.0") && is_pci_address("0000:6a:1f.7"));
        for not in ["0000.01:00:0", "0000:01:00.8", "01:00.0", "0000:01:00", "0000:01:00.0/../..", "0000:01:00.0 -x", "", "000g:01:00.0"] {
            assert!(!is_pci_address(not), "{not:?} is no PCI address");
        }
    }

    #[test]
    fn what_this_process_holds_of_a_card_is_counted_once_and_only_on_that_card() {
        assert_eq!(nvidia_smi_mib("0\n"), Some(0), "nothing free is a figure, not an unread one");
        let report = "<fb_memory_usage><free>3200 MiB</free></fb_memory_usage>
            <processes>
              <process_info><pid>2219</pid><used_memory>323 MiB</used_memory></process_info>
              <process_info><pid>4242</pid><type>G</type><used_memory>412 MiB</used_memory></process_info>
              <process_info><pid>4242</pid><type>C</type><used_memory>100 MiB</used_memory></process_info>
            </processes>";
        let available = nvidia_available(report, 4242);
        assert_eq!(available, Some((3200 + 512) << 20));
        assert!(crate::room::fine_detail_run_fits("GPU", available).is_ok());
        assert_eq!(nvidia_available(report, 1), Some(3200 << 20));
        assert_eq!(nvidia_available(&report.replace("412 MiB", "N/A"), 4242), None);
        assert_eq!(nvidia_available(&report.replace("<processes>", ""), 4242), None);
        let handle = |pdev: &str, client: u32, vram: &str| {
            format!("pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-client-id:\t{client}\ndrm-memory-vram:\t{vram}\n")
        };
        let current = handle("0000:03:00.0", 7, "512 MiB").replace("drm-memory-vram", "drm-resident-vram");
        let both = format!("{current}drm-memory-vram:\t511 MiB\n");
        for entry in [current, both] {
            let own = fdinfo_vram([Ok(entry)], "0000:03:00.0").unwrap();
            assert_eq!(own, 512 << 20);
            assert!(crate::room::fine_detail_run_fits("GPU", Some((3200 << 20) + own)).is_ok());
        }
        let texts = vec![
            handle("0000:03:00.0", 7, "2048 KiB"),
            handle("0000:03:00.0", 7, "2048 KiB"),
            handle("0000:03:00.0", 9, "3 MiB"),
            handle("0000:17:00.0", 11, "4096 KiB"),
            "pos:\t0\nflags:\t02\n".to_owned(),
        ];
        assert_eq!(fdinfo_vram(texts.into_iter().map(Ok), "0000:03:00.0"), Some((2 + 3) << 20), "one client's two handles count once; another card not at all");
    }

    #[test]
    fn missing_client_memory_is_unknown_but_a_reported_zero_is_real() {
        let address = "0000:03:00.0";
        let client = |id, reading: &str| format!("drm-pdev: {address}\ndrm-client-id: {id}\n{reading}");
        let zero = client(1, "drm-resident-vram: 0 MiB");
        assert_eq!(fdinfo_vram([Ok(zero)], address), Some(0));
        for missing in ["", "drm-resident-vram: N/A", "drm-memory-vram: 5 unknown"] {
            let clients = [client(1, "drm-resident-vram: 128 MiB"), client(2, missing)];
            assert_eq!(fdinfo_vram(clients.map(Ok), address), None);
        }
    }

    #[test]
    fn an_incomplete_scan_cannot_rule_out_reusable_vram() {
        let address = "0000:03:00.0";
        let known = || Ok(format!("drm-pdev: {address}\ndrm-client-id: 1\ndrm-resident-vram: 128 MiB"));
        let unidentified = "drm-driver: amdgpu\ndrm-client-id: 2\ndrm-resident-vram: 512 MiB";
        for record in [Err(std::io::ErrorKind::PermissionDenied.into()), Ok(unidentified.to_owned()), Ok(format!("{unidentified}\ndrm-pdev: N/A"))] {
            assert_eq!(fdinfo_vram([known(), record], address), None);
        }
        let other_card = Ok(format!("{unidentified}\ndrm-pdev: 0000:04:00.0"));
        let other_driver = Ok("drm-driver: i915\ndrm-client-id: 3".to_owned());
        assert_eq!(fdinfo_vram([known(), other_card, other_driver], address), Some(128 << 20));
    }

    #[test]
    fn the_accepted_card_is_kept_until_it_is_forgotten() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(accepted_card(dir.path()), None);
        set_accepted_card(dir.path(), Some("Some GPU")).unwrap();
        assert_eq!(accepted_card(dir.path()).as_deref(), Some("Some GPU"));
        set_accepted_card(dir.path(), None).unwrap();
        assert_eq!(accepted_card(dir.path()), None);
        assert!(set_accepted_card(dir.path(), None).is_ok(), "forgetting twice is not an error");
    }
}
