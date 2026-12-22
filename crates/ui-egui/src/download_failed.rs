//! The window that opens when a model's download fails, and only then: what went wrong, what to do about it, and the
//! way around it — the model's files opened in a browser, then chosen from where the browser saved them. Those files
//! go through the engine's `models.install_files`, on the terms the download was started on.

use crate::app::{RePixelApp, size_text};
use craft::behavior::IconId;
use craft::egui::Ui;
use craft::theme::TypeRole;
use craft::theme::variant::Tone;
use craft::ui::buttons::Button;
use craft::ui::contract::{Bind, Props as _, Show as _, ShowContainer as _};
use craft::ui::dialog::Dialog;
use craft::ui::display::{Divider, Icon, Shade, Text};
use craft::ui::layout::RowAlign;
use craft::ui::layout_components::{Row, Stack};
use craft::ui::notices::Notice;
use craft::ui::primitives::IconSpec;
use craft::ui::sections::{DialogRole, FooterButton, GroupBox};
use repixel_core::{DownloadProblem, DownloadReason, JobId, JobState};
use repixel_engine::{DownloadModel, JobEntry};

/// A download that failed for a reason the person can do something about, while its window is open.
pub(crate) struct FailedDownload {
    pub(crate) model: DownloadModel,
    pub(crate) problem: DownloadProblem,
    /// The install from the files chosen in the window, until it ends: the window then closes, or says what is wrong
    /// with them.
    pub(crate) installing: Option<JobId>,
}

/// Follows `entry`, a download or an install from files that changed; `model` is what it installs. A failure with a
/// cause opens the window, unless it is already open: the panel says beside each model what happened to it.
pub(crate) fn follow(open: &mut Option<FailedDownload>, entry: &JobEntry, model: Option<DownloadModel>) {
    let ours = open.as_ref().is_some_and(|w| w.installing == Some(entry.id));
    match (&entry.state, &entry.problem, model) {
        (JobState::Failed { .. }, Some(problem), Some(model)) if ours || open.is_none() => {
            *open = Some(FailedDownload { model, problem: problem.clone(), installing: None });
        }
        (JobState::Queued | JobState::Running { .. }, ..) => {}
        _ if ours => *open = None,
        _ => {}
    }
}

/// Shows the window while a failed download has one and no other window is open.
pub(crate) fn show(ui: &mut Ui, app: &mut RePixelApp) {
    if app.other_window_open() {
        return;
    }
    let Some(window) = app.failed_download.as_ref() else { return };
    let tr = app.tr().clone();
    let (model, problem) = (window.model, &window.problem);
    let busy = window.installing.is_some();
    let chosen_by_hand = matches!(problem.reason, DownloadReason::WrongFile | DownloadReason::FileMissing);
    let title = if chosen_by_hand { tr.t("Model Not Installed") } else { tr.t("Download Failed") };
    let what = tr.t(problem.reason.what()).replace("{}", problem.site.as_deref().unwrap_or_default());
    let can_choose = app.can_pick();
    let mut open = true;
    let mut choose = false;
    let mut address = None;
    let buttons = [FooterButton::new(tr.t("Try Again"), DialogRole::Accept).enabled(!busy), FooterButton::new(tr.t("Close"), DialogRole::Cancel)];
    let out = Dialog::new(title).opened(Bind::bound(&mut open)).buttons(buttons).show(ui, |ui, _| {
        let _ = Text::new(model.label()).shade(Shade::Muted).show(ui);
        let gap = ui.spacing().item_spacing.y;
        ui.add_space(gap);
        let _ = Notice::new(Tone::Bad, tr.t(problem.reason.advice())).title(what.clone()).show(ui);
        ui.add_space(gap);
        let _ = GroupBox::new(tr.t("Install it by hand"), None).show(ui, |ui, _| {
            for file in &problem.files {
                let from = tr.t("{size} from {site}").replace("{size}", &size_text(file.bytes)).replace("{site}", &file.site);
                step(ui, "file", file.file.clone(), from, |ui| {
                    let visible = tr.t("Open in Browser");
                    let button = Button::new(format!("{visible}: {}", file.file)).painted(visible).tooltip(file.address.clone());
                    if button.show(ui).clicked() {
                        address = Some(file.address.clone());
                    }
                });
                Divider::horizontal().show(ui);
            }
            let many = problem.files.len() > 1;
            let label = if many { tr.t("Then choose the downloaded files") } else { tr.t("Then choose the downloaded file") };
            let detail = if busy { tr.t("Installing\u{2026}") } else { tr.t("RePixel checks each file before installing") };
            step(ui, "folder", label, detail, |ui| {
                if Button::new(tr.t("Choose Files\u{2026}")).enabled(can_choose).loading(busy).show(ui).clicked() {
                    choose = true;
                }
            });
        });
    });
    let again = out.picked == Some(0) && !busy;
    if let Some(address) = address {
        app.open_in_browser(&address);
    }
    if choose {
        app.pick_downloaded_files(model);
    }
    if again || out.closed.is_some() || !open {
        app.failed_download = None;
    }
    if again {
        app.retry_download(model);
    }
}

/// One line of the box: what it is about, with `detail` under it, and its button at the far end.
fn step(ui: &mut Ui, icon: &'static str, label: String, detail: String, mut button: impl FnMut(&mut Ui)) {
    let _ = Row::new().fill_width().align(RowAlign::SpaceBetween).show(ui, |ui, _| {
        let _ = Row::new().show(ui, |ui, _| {
            let _ = Icon::new(IconSpec::svg(IconId::new(icon))).show(ui);
            let _ = Stack::new().show(ui, |ui, _| {
                let _ = Text::new(label.clone()).role(TypeRole::BodyStrong).show(ui);
                let _ = Text::new(detail.clone()).role(TypeRole::Caption).shade(Shade::Muted).show(ui);
            });
        });
        button(ui);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use repixel_engine::JobKind;

    fn job(id: u64, state: JobState, problem: Option<DownloadReason>) -> JobEntry {
        JobEntry {
            id: JobId::new(id),
            kind: JobKind::Download,
            image: None,
            name: String::new(),
            state,
            cancel_requested: false,
            output: None,
            output_bytes: None,
            warnings: Vec::new(),
            seconds_left: None,
            problem: problem.map(|reason| DownloadProblem { reason, site: None, files: Vec::new() }),
        }
    }

    fn failed(id: u64, problem: Option<DownloadReason>) -> JobEntry {
        job(id, JobState::Failed { message: String::new() }, problem)
    }

    fn shown(open: &Option<FailedDownload>) -> Option<(DownloadModel, DownloadReason)> {
        open.as_ref().map(|w| (w.model, w.problem.reason))
    }

    #[test]
    fn only_a_failure_with_a_cause_opens_the_window_and_the_first_one_stays() {
        let mut open = None;
        for quiet in
            [job(1, JobState::Running { done: 1, total: 2 }, None), job(1, JobState::Finished, None), job(1, JobState::Cancelled, None), failed(1, None)]
        {
            follow(&mut open, &quiet, Some(DownloadModel::Art));
            assert!(open.is_none(), "{:?}", quiet.state);
        }
        follow(&mut open, &failed(2, Some(DownloadReason::Blocked)), Some(DownloadModel::Art));
        follow(&mut open, &failed(3, Some(DownloadReason::NoAnswer)), Some(DownloadModel::Text));
        assert_eq!(shown(&open), Some((DownloadModel::Art, DownloadReason::Blocked)));
    }

    #[test]
    fn the_window_stays_while_the_chosen_files_install_then_closes_or_says_what_is_wrong_with_them() {
        let installing = || {
            let problem = DownloadProblem { reason: DownloadReason::Blocked, site: None, files: Vec::new() };
            Some(FailedDownload { model: DownloadModel::Art, problem, installing: Some(JobId::new(5)) })
        };
        let after = |entry: JobEntry| {
            let mut open = installing();
            follow(&mut open, &entry, Some(DownloadModel::Art));
            shown(&open)
        };
        let still = Some((DownloadModel::Art, DownloadReason::Blocked));
        assert_eq!(after(job(5, JobState::Running { done: 1, total: 2 }, None)), still);
        assert_eq!(after(job(4, JobState::Finished, None)), still, "another download's end is not this one's");
        assert_eq!(after(job(5, JobState::Finished, None)), None);
        assert_eq!(after(failed(5, None)), None, "the panel says why");
        assert_eq!(after(failed(5, Some(DownloadReason::WrongFile))), Some((DownloadModel::Art, DownloadReason::WrongFile)));
    }
}
