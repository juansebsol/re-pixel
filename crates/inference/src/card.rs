//! The graphics card Fine detail runs on and, on Windows, how much memory of its own it has: the figure its display
//! driver records in the registry (`HardwareInformation.qwMemorySize`, 64-bit; the older 32-bit figure stops at 4 GB),
//! in the driver entry whose hardware id names the card's PCI vendor and device, whoever makes the card.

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
        // Said before the card is opened: a driver that crashes there ends the app without another word.
        log::info!("opening the graphics card for the models");
        let Some(card) = repixel_upscale_diffusion::graphics_card() else {
            log::info!("no graphics card answered");
            return None;
        };
        let memory = card.pci.and_then(|(vendor, device)| driver_memory(vendor, device));
        log::info!("the models' graphics card is {}", card.name);
        Some(Card { name: card.name, memory })
    })
    .clone()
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

/// Off Windows nothing is read: a Mac's memory is its card's, and Linux is not offered Fine detail.
#[cfg(not(windows))]
fn driver_memory(_vendor: u32, _device: u32) -> Option<u64> {
    None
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
