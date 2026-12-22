//! Whether this computer has room for a large model: its memory, its graphics card's own memory on a PC, and free disk
//! for the files an install writes. What cannot be read is not guessed: an unknown memory or disk figure refuses
//! nothing, and a PC whose graphics card's memory cannot be read is refused, since nothing else shows it is enough,
//! unless the person says the card has enough and accepts the risk ([`UnreadCard`]). A card whose memory is read and is
//! too small is refused outright.

use std::path::{Path, PathBuf};

use crate::card::{self, Card};

/// The least memory the fine-detail model is installed and run with: a run peaks at 8.5–9 GB, and below this a Mac
/// swaps and becomes many times slower (the repository owner's decision, docs/design/kandinsky-imagesr.md). A PC
/// needs as much: the transformer waits in it, about 4.4 GB, while the graphics card works on the VAE.
pub const FINE_DETAIL_MIN_MEMORY: u64 = 16 << 30;
/// The least memory of its own a PC's graphics card needs for the fine-detail model. The model takes turns with the
/// VAE on the card and goes to it a block at a time, and the VAE makes its large layers in strips, so a 1024-px tile
/// holds about 2.5 GB of Burn's memory at the peak (measured through Burn on an Apple M4,
/// docs/progress/2026-12-11-fine-detail-4gb-card.md), which leaves Windows and the graphics runtime their share of
/// 4 GB. It was 8 GB until then, when the whole transformer went to the card for its step.
pub const FINE_DETAIL_MIN_CARD_MEMORY: u64 = 4 << 30;
/// What Windows must show of a PC's memory for it to count as [`FINE_DETAIL_MIN_MEMORY`]: a 16 GB PC shows a little
/// less, since some is kept for the hardware, and no PC has 15 GB.
const PC_MEMORY_SEEN: u64 = 15 << 30;
/// What a card's driver must record for it to count as [`FINE_DETAIL_MIN_CARD_MEMORY`]: 4 GB cards record 4 GB; half
/// a gigabyte under is left for a driver that leaves out what it keeps for itself, and the next smaller cards have 3 GB.
const CARD_MEMORY_SEEN: u64 = FINE_DETAIL_MIN_CARD_MEMORY - (512 << 20);
/// Why Fine detail is refused on a system it has not been tested on.
const NOT_TESTED: &str = "Fine detail runs on a Mac and on Windows PCs for now. On Linux it comes once it has been tested there.";
/// Why Fine detail is refused on an Intel Mac unless the person asks for it ([`INTEL_MAC_OPT_IN`]).
const NOT_TESTED_INTEL_MAC: &str = "Fine detail has not been tested on Intel Macs, where it runs without Apple silicon's graphics and is much \
     slower. To try it anyway, at your own risk, start RePixel with REPIXEL_FINE_DETAIL_ON_INTEL_MAC=1.";
/// The environment variable that offers Fine detail on an Intel Mac, set to `1`: untested there, so asked for on purpose.
pub const INTEL_MAC_OPT_IN: &str = "REPIXEL_FINE_DETAIL_ON_INTEL_MAC";
/// Free disk kept beyond what an install writes, so the disk is never filled to the last byte.
pub(crate) const DISK_MARGIN: u64 = 512 << 20;

/// The systems Fine detail is judged for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum System {
    /// A Mac with Apple silicon: its graphics card shares the computer's memory.
    Mac,
    /// A Mac with an Intel processor: its Intel or AMD graphics run the model's Burn route, untested, so Fine detail is
    /// offered only when the person asks for it ([`INTEL_MAC_OPT_IN`]).
    IntelMac,
    /// A Windows PC: its graphics card has memory of its own, which the model needs as well as the PC's.
    Windows,
    /// Anything else (Linux): not offered until it has been tested there (docs/design/windows-linux.md).
    Other,
}

impl System {
    /// The system RePixel was built for.
    pub(crate) const HERE: System = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        System::Mac
    } else if cfg!(target_os = "macos") {
        System::IntelMac
    } else if cfg!(windows) {
        System::Windows
    } else {
        System::Other
    };
}

/// What the fine-detail model is judged on: the system, its memory and, on a PC, its graphics card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Computer {
    pub system: System,
    /// The computer's memory; `None` where it cannot be read.
    pub memory: Option<u64>,
    /// On a PC, the graphics card the model would run on; `None` where none answers (and off Windows, unread).
    pub card: Option<Card>,
    /// Whether the person accepted running Fine detail on that card at their own risk, its memory unread.
    pub card_accepted: bool,
}

impl Computer {
    /// This computer, with what was accepted in the models folder `models` where known. On Windows its graphics card
    /// is opened the first time, and read once.
    pub(crate) fn this_one(models: Option<&Path>) -> Self {
        let system = System::HERE;
        let card = if system == System::Windows { card::this_card() } else { None };
        let card_accepted = match (&card, models) {
            (Some(Card { name, memory: None }), Some(models)) => card::accepted_card(models).as_deref() == Some(name.as_str()),
            _ => false,
        };
        Computer { system, memory: total_memory(), card, card_accepted }
    }

    /// The name of this PC's graphics card when its memory could not be read.
    pub(crate) fn unread_card(&self) -> Option<&str> {
        match &self.card {
            Some(Card { name, memory: None }) if self.system == System::Windows => Some(name),
            _ => None,
        }
    }
}

/// This computer's memory in bytes; `None` where it cannot be read.
pub(crate) fn total_memory() -> Option<u64> {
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

/// Whether the fine-detail model fits `computer`: offered there ([`fine_detail_offered`]), a Mac's memory at least
/// [`FINE_DETAIL_MIN_MEMORY`], and `free` disk at least `writes` plus a margin. A sentence a person can act on when
/// it does not.
pub(crate) fn fine_detail_fits(computer: &Computer, free: Option<u64>, writes: u64) -> Result<(), String> {
    fine_detail_offered(computer)?;
    if matches!(computer.system, System::Mac | System::IntelMac)
        && let Some(memory) = computer.memory.filter(|m| *m < FINE_DETAIL_MIN_MEMORY)
    {
        return Err(format!("Fine detail needs a Mac with at least {} GB of memory; this one has {}.", FINE_DETAIL_MIN_MEMORY >> 30, gb_memory(memory)));
    }
    let needed = writes.saturating_add(DISK_MARGIN);
    if let Some(free) = free.filter(|f| *f < needed) {
        return Err(format!("Installing Fine detail needs about {} free on the disk that holds the models; {} is free.", gb(needed), gb(free)));
    }
    Ok(())
}

/// Whether Fine detail is offered on `computer` at all: on any Mac with Apple silicon; on an Intel Mac when the person
/// set [`INTEL_MAC_OPT_IN`] to `1`; on a Windows PC whose graphics card has at least
/// [`FINE_DETAIL_MIN_CARD_MEMORY`] of its own (or whose card's memory could not be read, once the person accepted it at
/// their own risk) and whose memory is at least [`FINE_DETAIL_MIN_MEMORY`]; nowhere else. Installing and running both
/// ask, so a tool found in the shared store (one carried over from another computer, say) does not run where it is not
/// offered either.
pub(crate) fn fine_detail_offered(computer: &Computer) -> Result<(), String> {
    match computer.system {
        System::Mac => Ok(()),
        System::IntelMac => intel_mac_offered(std::env::var(INTEL_MAC_OPT_IN).is_ok_and(|v| v.trim() == "1")),
        System::Other => Err(NOT_TESTED.to_owned()),
        System::Windows => {
            // What is known to fall short first: no acceptance lifts it.
            let mut short = Vec::new();
            match &computer.card {
                None => short.push("no graphics card answered".to_owned()),
                Some(Card { name, memory: Some(m) }) if *m < CARD_MEMORY_SEEN => short.push(format!("{name} has {}", gb_memory(*m))),
                Some(_) => {}
            }
            if let Some(m) = computer.memory.filter(|m| *m < PC_MEMORY_SEEN) {
                short.push(format!("this PC has {} of memory", gb_memory(m)));
            }
            if !short.is_empty() {
                return Err(format!(
                    "Fine detail needs a graphics card with at least {} GB of its own memory and a PC with at least {} GB of memory; {}.",
                    FINE_DETAIL_MIN_CARD_MEMORY >> 30,
                    FINE_DETAIL_MIN_MEMORY >> 30,
                    short.join(", and ")
                ));
            }
            match computer.unread_card() {
                Some(name) if !computer.card_accepted => Err(format!(
                    "RePixel cannot read how much memory {name} has of its own (VRAM), and Fine detail needs at least {} GB of it. If \
                     the card has that much, Fine detail can be installed and run anyway, at your own risk.",
                    FINE_DETAIL_MIN_CARD_MEMORY >> 30
                )),
                _ => Ok(()),
            }
        }
    }
}

/// Whether Fine detail is offered on an Intel Mac: only when the person asked for it.
fn intel_mac_offered(opted_in: bool) -> Result<(), String> {
    if opted_in { Ok(()) } else { Err(NOT_TESTED_INTEL_MAC.to_owned()) }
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

/// A PC whose graphics card's memory could not be read, so nothing shows the card has enough for Fine detail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnreadCard {
    /// Refused for that alone: the person may say the card has at least [`FINE_DETAIL_MIN_CARD_MEMORY`] of its own and
    /// install and run Fine detail anyway, at their own risk ([`crate::Inference::accept_unread_card`]).
    MayAccept,
    /// The person accepted it: Fine detail installs and runs on this card at their own risk.
    Accepted,
}

/// The fine-detail model's [`Room`] on `computer` for an install that writes `writes` bytes.
pub(crate) fn fine_detail_room(computer: &Computer, free: Option<u64>, writes: u64) -> Room {
    let pc = computer.system == System::Windows;
    let mut refusal = fine_detail_fits(computer, free, writes).err();
    let unread_card = match computer.unread_card() {
        None => None,
        Some(_) if computer.card_accepted => Some(UnreadCard::Accepted),
        // Offered only where accepting is all the install needs; otherwise what else stops it is said first.
        Some(_) => match fine_detail_fits(&Computer { card_accepted: true, ..computer.clone() }, free, writes) {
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
        memory: FINE_DETAIL_MIN_MEMORY,
        memory_here: computer.memory,
        card_memory: pc.then_some(FINE_DETAIL_MIN_CARD_MEMORY),
        card_here: computer.card.clone().filter(|_| pc),
        unread_card,
        refusal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mac(memory: Option<u64>) -> Computer {
        Computer { system: System::Mac, memory, card: None, card_accepted: false }
    }

    fn pc(memory: Option<u64>, card: Option<(&str, Option<u64>)>) -> Computer {
        let card = card.map(|(name, memory)| Card { name: name.to_owned(), memory });
        Computer { system: System::Windows, memory, card, card_accepted: false }
    }

    #[test]
    fn too_little_memory_or_disk_is_refused_and_unknowns_are_not() {
        let enough = Some(FINE_DETAIL_MIN_MEMORY);
        assert!(fine_detail_fits(&mac(enough), Some(20_000_000_000), 12_000_000_000).is_ok());
        assert!(fine_detail_fits(&mac(Some(FINE_DETAIL_MIN_MEMORY / 2)), Some(u64::MAX), 0).is_err(), "an 8 GB Mac");
        assert!(fine_detail_fits(&mac(enough), Some(12_000_000_000), 12_000_000_000).is_err(), "no margin left");
        assert!(fine_detail_fits(&mac(None), None, u64::MAX).is_ok(), "what cannot be read refuses nothing");
        let linux = Computer { system: System::Other, memory: enough, card: None, card_accepted: false };
        assert!(fine_detail_room(&linux, Some(u64::MAX), 0).refusal.is_some(), "off the Mac and Windows, before any download");
        let short = fine_detail_room(&mac(enough), Some(12_000_000_000), 12_000_000_000);
        assert!(short.refusal.is_some() && short.disk > 12_000_000_000, "the room reports the refusal and the margin it needs");
        assert!(short.card_memory.is_none() && short.card_here.is_none(), "a Mac's card shares its memory");
    }

    #[test]
    fn an_intel_mac_is_offered_fine_detail_only_when_asked_and_the_refusal_says_how() {
        assert!(intel_mac_offered(false).is_err_and(|why| why.contains(INTEL_MAC_OPT_IN)), "the refusal names the variable to set");
        assert!(intel_mac_offered(true).is_ok());
        // Asked for or not, an Intel Mac's memory is judged as an Apple-silicon Mac's is.
        let small = Computer { system: System::IntelMac, memory: Some(FINE_DETAIL_MIN_MEMORY / 2), card: None, card_accepted: false };
        assert!(fine_detail_fits(&small, Some(u64::MAX), 0).is_err(), "an 8 GB Intel Mac");
    }

    #[test]
    fn a_pc_needs_its_card_and_its_memory_and_says_which_is_missing() {
        let card = |gb: u64| Some(("Some GPU", Some(gb << 30)));
        let seen_16 = Some((16 << 30) - (300 << 20));
        assert!(fine_detail_fits(&pc(seen_16, card(8)), Some(u64::MAX), 0).is_ok(), "a 16 GB PC as Windows shows it, an 8 GB card");
        assert!(fine_detail_offered(&pc(None, card(12))).is_ok(), "the PC's memory unread refuses nothing");
        assert!(fine_detail_offered(&pc(seen_16, card(4))).is_ok(), "a 4 GB card");
        let small_card = fine_detail_offered(&pc(seen_16, card(3))).err().unwrap_or_default();
        assert!(small_card.contains("Some GPU") && !small_card.contains("this PC"), "{small_card}");
        let small_pc = fine_detail_offered(&pc(Some(8 << 30), card(8))).err().unwrap_or_default();
        assert!(small_pc.contains("this PC") && !small_pc.contains("Some GPU"), "{small_pc}");
        let both = fine_detail_offered(&pc(Some(8 << 30), card(2))).err().unwrap_or_default();
        assert!(both.contains("this PC") && both.contains("Some GPU"), "{both}");
        assert!(fine_detail_offered(&pc(seen_16, None)).is_err(), "no card");
        let room = fine_detail_room(&pc(seen_16, card(8)), Some(1), 12_000_000_000);
        assert!(room.refusal.is_some() && room.card_memory.is_some() && room.card_here.is_some(), "the disk is still checked, and the card shown");
        assert!(room.unread_card.is_none(), "a card whose memory is read is never offered at the person's own risk");
        assert!(fine_detail_room(&pc(seen_16, card(3)), Some(u64::MAX), 0).unread_card.is_none(), "too small, read: refused outright");
    }

    #[test]
    fn a_card_whose_memory_cannot_be_read_is_refused_unless_the_person_accepts_it() {
        let seen_16 = Some((16 << 30) - (300 << 20));
        let unread = pc(seen_16, Some(("Some GPU", None)));
        let room = fine_detail_room(&unread, Some(u64::MAX), 0);
        let refusal = room.refusal.unwrap_or_default();
        assert!(refusal.contains("Some GPU") && refusal.contains(&format!("{} GB", FINE_DETAIL_MIN_CARD_MEMORY >> 30)), "says what it needs: {refusal}");
        assert_eq!(room.unread_card, Some(UnreadCard::MayAccept));
        let accepted = Computer { card_accepted: true, ..unread.clone() };
        assert!(fine_detail_offered(&accepted).is_ok(), "accepted, it runs");
        let room = fine_detail_room(&accepted, Some(u64::MAX), 0);
        assert!(room.refusal.is_none() && room.unread_card == Some(UnreadCard::Accepted));
        // Where something else stops it, that is said and accepting is not offered: it would not be enough.
        let small_pc = fine_detail_room(&pc(Some(8 << 30), Some(("Some GPU", None))), Some(u64::MAX), 0);
        assert!(small_pc.refusal.is_some_and(|r| r.contains("this PC")) && small_pc.unread_card.is_none());
        let no_disk = fine_detail_room(&unread, Some(1), 12_000_000_000);
        assert!(no_disk.refusal.is_some_and(|r| r.contains("free")) && no_disk.unread_card.is_none());
    }

    #[test]
    fn this_computers_figures_are_read() {
        assert!(total_memory().is_some_and(|m| m > 1 << 30));
        assert!(free_disk(&std::env::temp_dir().join("a/folder/not/made/yet")).is_some());
    }
}
