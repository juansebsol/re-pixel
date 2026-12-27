//! The choice between Fine detail's two versions, at the top of its download window: the full one, and the light one for
//! computers with less memory. The one for this computer is marked as recommended. One this computer has too little
//! memory for stays in view, cannot be chosen, and says why.

use crate::tr::Tr;
use craft::egui::Ui;
use craft::theme::TypeRole;
use craft::theme::variant::{Emphasis, Tone, Variant};
use craft::ui::choice::{Radio, RadioGroup};
use craft::ui::contract::{Bind, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Badge, Divider, Shade, Text};
use craft::ui::layout::RowAlign;
use craft::ui::layout_components::{Row, Stack};
use craft::ui::sections::GroupBox;
use repixel_core::FineDetailVersion;
use repixel_engine::Needs;

/// One version as the window offers it.
pub(crate) struct Offered<'a> {
    pub(crate) version: FineDetailVersion,
    /// What installing it needs of this computer.
    pub(crate) needs: Option<&'a Needs>,
    pub(crate) installed: bool,
}

/// A version's name in the interface.
pub(crate) fn name(version: FineDetailVersion) -> &'static str {
    match version {
        FineDetailVersion::Full => "Full",
        FineDetailVersion::Light => "Light",
    }
}

/// What a version is good for, or why it cannot be chosen here.
fn about(tr: &Tr, offered: &Offered<'_>) -> String {
    if let Some(needs) = offered.needs.filter(|n| n.short_of_memory) {
        let wanted = tr.t("Needs {} GiB reported").replace("{}", &(needs.memory >> 30).to_string());
        let Some(here) = needs.reported_memory_gib() else { return wanted };
        return format!("{wanted}. {}", tr.t("This computer has {} GiB.").replace("{}", &format!("{here:.2}")));
    }
    match offered.version {
        FineDetailVersion::Full => tr.t("The most detail."),
        FineDetailVersion::Light => tr.t("Half the size, uses less memory. A little weaker, most of all on very blurry photos."),
    }
}

/// Draws the choice with `shown` picked, and returns the version picked now, if one was.
pub(crate) fn choice(ui: &mut Ui, tr: &Tr, shown: FineDetailVersion, offered: &[Offered<'_>]) -> Option<FineDetailVersion> {
    let mut picked = None;
    let _ = GroupBox::new(tr.t("Version"), None).show(ui, |ui, _| {
        let out = RadioGroup::new(tr.t("Version"), Bind::given(shown)).show(ui, |ui, _| {
            for (at, one) in offered.iter().enumerate() {
                if at > 0 {
                    Divider::horizontal().show(ui);
                }
                let about = about(tr, one);
                let can_choose = !one.needs.is_some_and(|n| n.short_of_memory);
                let mut tags = Vec::new();
                if can_choose && one.needs.is_some_and(|n| n.recommended == Some(true)) {
                    tags.push((tr.t("Recommended"), Tone::Accent));
                }
                if one.installed {
                    tags.push((tr.t("Installed"), Tone::Good));
                }
                // A screen reader hears the tags and the line under the name with the choice itself.
                let mut heard: Vec<String> = tags.iter().map(|(tag, _)| format!("{tag}.")).collect();
                heard.push(about.clone());
                let _ = Row::new().fill_width().align(RowAlign::SpaceBetween).show(ui, |ui, _| {
                    let _ = Stack::new().show(ui, |ui, _| {
                        Radio::new(one.version).label(tr.t(name(one.version))).description(heard.join(" ")).enabled(can_choose).show(ui);
                        let _ = Row::new().show(ui, |ui, _| {
                            // Under the name, past the button.
                            ui.add_space(ui.spacing().icon_width);
                            let _ = Text::new(about.clone()).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
                        });
                    });
                    let _ = Row::new().show(ui, |ui, _| {
                        for (tag, tone) in &tags {
                            let _ = Badge::new(tag.clone()).variant(Variant::look(Emphasis::Soft, *tone)).show(ui);
                        }
                    });
                });
            }
        });
        picked = out.output.events.committed().copied();
    });
    picked
}

#[cfg(test)]
mod tests {
    use super::*;
    use craft::ui::testing::Fixture;
    use std::cell::Cell;
    use std::rc::Rc;

    fn needs(memory: u64, here: u64, recommended: bool) -> Needs {
        Needs {
            disk: 10 << 30,
            disk_free: Some(100 << 30),
            folder: None,
            memory: memory << 30,
            memory_here: Some(here << 30),
            short_of_memory: here < memory,
            recommended: Some(recommended),
            card_memory: Some(4 << 30),
            card_memory_here: Some(8 << 30),
            card: None,
            unread_card: None,
            seconds_per_tile: None,
            setup_seconds: None,
            refusal: None,
        }
    }

    /// The choice on a PC with `here` GB of memory, and what is picked in it.
    fn on_a_pc_with(here: u64) -> (Fixture, Rc<Cell<FineDetailVersion>>) {
        let small = here < 16;
        let picked = Rc::new(Cell::new(if small { FineDetailVersion::Light } else { FineDetailVersion::Full }));
        let now = picked.clone();
        let fixture = Fixture::new(move |ui| {
            let (full, light) = (needs(16, here, !small), needs(8, here, small));
            let offered = [
                Offered { version: FineDetailVersion::Full, needs: Some(&full), installed: false },
                Offered { version: FineDetailVersion::Light, needs: Some(&light), installed: false },
            ];
            if let Some(version) = choice(ui, &Tr::english(), now.get(), &offered) {
                now.set(version);
            }
        });
        (fixture, picked)
    }

    fn click(fixture: &mut Fixture, name: &str) {
        let version = fixture.by_label(name);
        assert!(version.is_some(), "{name} is in view");
        if let Some(version) = version {
            fixture.click(&version).settle();
        }
    }

    #[test]
    fn a_one_byte_shortfall_stays_visible_in_the_version_picker() {
        let mut full = needs(15, 14, false);
        full.memory_here = Some(full.memory - 1);
        let offer = Offered { version: FineDetailVersion::Full, needs: Some(&full), installed: false };
        let text = about(&Tr::english(), &offer);
        assert!(text.contains("15 GiB") && text.contains("14.99 GiB"), "{text}");
    }

    /// With enough memory either version can be chosen; with too little for the full one it stays in view, says why, and
    /// a click on it chooses nothing.
    #[test]
    fn a_version_this_pc_has_too_little_memory_for_is_shown_but_cannot_be_chosen() {
        let (mut fixture, picked) = on_a_pc_with(16);
        fixture.settle();
        click(&mut fixture, "Light");
        assert_eq!(picked.get(), FineDetailVersion::Light);
        click(&mut fixture, "Full");
        assert_eq!(picked.get(), FineDetailVersion::Full);

        let (mut fixture, picked) = on_a_pc_with(8);
        fixture.settle();
        click(&mut fixture, "Full");
        assert_eq!(picked.get(), FineDetailVersion::Light);
        let texts: Vec<String> = fixture.texts().iter().map(|t| t.text.clone()).collect();
        assert!(texts.iter().any(|t| t.contains("16 GiB") && t.contains("8.00 GiB")), "it says what is missing: {texts:?}");
        assert_eq!(texts.iter().filter(|t| *t == "Recommended").count(), 1, "{texts:?}");
    }
}
