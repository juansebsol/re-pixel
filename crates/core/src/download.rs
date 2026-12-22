//! Why a model's files did not arrive, as the interface, the CLI and automation report it.

use serde::{Deserialize, Serialize};
use std::fmt;

/// A model whose files could not all be fetched (or, chosen by hand, were not the ones it needs): what went wrong,
/// at which site, and the files still to come, which can be downloaded in a browser and installed from there.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DownloadProblem {
    /// What went wrong.
    pub reason: DownloadReason,
    /// The site it went wrong at ("github.com"), where it was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub site: Option<String>,
    /// The model's files that are not in the models folder yet.
    pub files: Vec<WantedFile>,
}

/// One published file a model needs, and where to get it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WantedFile {
    /// The name its publisher gave it, which a browser saves it under. A file is recognised by its content, not by
    /// this.
    pub file: String,
    /// Its size in bytes.
    pub bytes: u64,
    /// The site it comes from.
    pub site: String,
    /// Its whole address, to open in a browser.
    pub address: String,
}

/// What went wrong with a download.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadReason {
    /// The site's name was not found: no connection, or a DNS problem.
    SiteNotFound,
    /// The site's name leads to an address on this computer or a private network, as a VPN's or proxy's stand-in
    /// addresses and some ad blockers do. The shared downloader refuses those.
    Redirected,
    /// The connection was refused or cut.
    Blocked,
    /// Nothing answered in time.
    NoAnswer,
    /// The site's certificate, or the secure connection itself, was not accepted.
    NotTrusted,
    /// The proxy the environment names did not pass the request on.
    Proxy,
    /// The site can be reached, but the transfer broke off.
    Interrupted,
    /// The site answered without the file, or with another one.
    NotServed,
    /// None of the files chosen by hand is one the model needs.
    WrongFile,
    /// The files chosen by hand are right, but the model needs more.
    FileMissing,
}

impl DownloadReason {
    /// What happened, in a sentence; `{}` stands for the site. English, the key of its translations.
    pub fn what(self) -> &'static str {
        match self {
            DownloadReason::SiteNotFound => "RePixel could not find {}.",
            DownloadReason::Redirected => "Something on this computer is redirecting {}.",
            DownloadReason::Blocked => "The connection to {} was blocked.",
            DownloadReason::NoAnswer => "{} did not answer.",
            DownloadReason::NotTrusted => "The secure connection to {} could not be verified.",
            DownloadReason::Proxy => "The proxy did not let RePixel reach {}.",
            DownloadReason::Interrupted => "The connection to {} was cut off.",
            DownloadReason::NotServed => "{} did not send the file.",
            DownloadReason::WrongFile => "None of the chosen files is one this model needs.",
            DownloadReason::FileMissing => "Some of this model's files are still missing.",
        }
    }

    /// What to do about it, in a sentence or two. English, the key of its translations.
    pub fn advice(self) -> &'static str {
        match self {
            DownloadReason::SiteNotFound => "Check your internet connection. A VPN or DNS setting can also cause this.",
            DownloadReason::Redirected => "A VPN, proxy or ad blocker can do this. Turn off its fake-IP or TUN mode, then try again.",
            DownloadReason::Blocked => "A firewall, a VPN or your network may be stopping it.",
            DownloadReason::NoAnswer => "Your connection may be slow, or a firewall or your network may be blocking it.",
            DownloadReason::NotTrusted => "An antivirus, a company network or a wrong clock can cause this.",
            DownloadReason::Proxy => "Check the proxy's address and that it is running, then try again.",
            DownloadReason::Interrupted => "Try again: the download continues where it stopped.",
            DownloadReason::NotServed => "The site may be busy. Try again later.",
            DownloadReason::WrongFile => "Check that the browser finished the download, and that it is a file listed here.",
            DownloadReason::FileMissing => "Download the ones listed here, then choose them too.",
        }
    }
}

/// What happened, naming the site.
impl fmt::Display for DownloadProblem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.reason.what().replace("{}", self.site.as_deref().unwrap_or("the site")))
    }
}
