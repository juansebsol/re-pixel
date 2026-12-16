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
    CARD.get_or_init(repixel_upscale_diffusion::graphics_card).clone()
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
        let texts = handles.filter_map(Result::ok).filter_map(|entry| std::fs::read_to_string(entry.path()).ok());
        return Some(free.saturating_add(fdinfo_vram(texts, address)));
    }
    match card.pci {
        Some((NVIDIA, _)) => {
            let free = nvidia_smi("--query-gpu=memory.free", address).as_deref().and_then(nvidia_smi_mib)?;
            let apps = nvidia_smi("--query-compute-apps=pid,used_memory", address).unwrap_or_default();
            Some(free.saturating_add(nvidia_smi_own(&apps, std::process::id())))
        }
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
    nvidia_smi("--query-gpu=memory.total", address).as_deref().and_then(nvidia_smi_bytes)
}

/// What `nvidia-smi` answers to `query` for the card at `address`, as CSV without a header or units; `None` where it
/// cannot be run or fails. Run without a shell.
#[cfg(target_os = "linux")]
fn nvidia_smi(query: &str, address: &str) -> Option<String> {
    let output = std::process::Command::new("nvidia-smi")
        .args([query, "--format=csv,noheader,nounits", "-i", address])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())?;
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// What the process `pid` holds of the card in `nvidia-smi`'s `pid,used_memory` lines (mebibytes), in bytes.
#[cfg(any(target_os = "linux", test))]
fn nvidia_smi_own(text: &str, pid: u32) -> u64 {
    text.lines()
        .filter_map(|line| line.split_once(','))
        .filter(|(p, _)| p.trim().parse::<u32>().ok() == Some(pid))
        .filter_map(|(_, m)| m.trim().parse::<u64>().ok())
        .fold(0u64, |sum, m| sum.saturating_add(m.saturating_mul(1 << 20)))
}

/// What this process holds of the card at `address`, in bytes, from the texts of its `/proc/self/fdinfo` entries: the
/// `drm-memory-vram` of each DRM client on that card (`drm-pdev`), once per client (`drm-client-id`), however many
/// handles it has open.
#[cfg(any(target_os = "linux", test))]
fn fdinfo_vram(texts: impl IntoIterator<Item = String>, address: &str) -> u64 {
    let mut clients = std::collections::BTreeMap::new();
    for text in texts {
        let field = |key: &str| text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':').map(str::trim));
        if field("drm-pdev") != Some(address) {
            continue;
        }
        let (Some(client), Some(vram)) = (field("drm-client-id"), field("drm-memory-vram")) else { continue };
        let mut parts = vram.split_whitespace();
        let unit = match parts.nth(1) {
            None => 1,
            Some("KiB") => 1 << 10,
            Some("MiB") => 1 << 20,
            Some(_) => continue,
        };
        let Some(bytes) = vram.split_whitespace().next().and_then(|n| n.parse::<u64>().ok()).and_then(|n| n.checked_mul(unit)) else { continue };
        clients.insert(client.to_owned(), bytes);
    }
    clients.values().fold(0u64, |sum, b| sum.saturating_add(*b))
}

/// Whether `text` is a PCI address as `domain:bus:device.function` (`0000:01:00.0`), and nothing else, before it is
/// put in a path or handed to a program.
#[cfg(any(target_os = "linux", test))]
fn is_pci_address(text: &str) -> bool {
    let parts: Vec<&str> = text.split([':', '.']).collect();
    matches!(parts.as_slice(), [d, b, s, f] if [(d, 4), (b, 2), (s, 2), (f, 1)].iter().all(|(p, n)| p.len() == *n && p.chars().all(|c| c.is_ascii_hexdigit())))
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
        for not in ["01:00.0", "0000:01:00", "0000:01:00.0/../..", "0000:01:00.0 -x", "", "000g:01:00.0"] {
            assert!(!is_pci_address(not), "{not:?} is no PCI address");
        }
    }

    #[test]
    fn what_this_process_holds_of_a_card_is_counted_once_and_only_on_that_card() {
        assert_eq!(nvidia_smi_mib("0\n"), Some(0), "nothing free is a figure, not an unread one");
        let apps = "2219, 323\n4242, 2659\n4242, 100\n795609, 14518\n";
        assert_eq!(nvidia_smi_own(apps, 4242), (2659 + 100) << 20, "every line of this process");
        assert_eq!(nvidia_smi_own(apps, 1), 0, "a process not on the card holds none of it");
        let handle = |pdev: &str, client: u32, vram: &str| {
            format!("pos:\t0\ndrm-driver:\tamdgpu\ndrm-pdev:\t{pdev}\ndrm-client-id:\t{client}\ndrm-memory-vram:\t{vram}\n")
        };
        let texts = vec![
            handle("0000:03:00.0", 7, "2048 KiB"),
            handle("0000:03:00.0", 7, "2048 KiB"),
            handle("0000:03:00.0", 9, "3 MiB"),
            handle("0000:17:00.0", 11, "4096 KiB"),
            "pos:\t0\nflags:\t02\n".to_owned(),
        ];
        assert_eq!(fdinfo_vram(texts, "0000:03:00.0"), (2 + 3) << 20, "one client's two handles count once; another card not at all");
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
