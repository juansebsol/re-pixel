//! Why a model's address cannot be reached.
//!
//! The shared downloader reports every connection failure as "could not reach the model source" and drops the cause.
//! After such a failure RePixel asks for the first byte of the same address with the same settings (the shared
//! certificate check, proxy rule and address guard) and reads the cause from that. Nothing is saved, and nothing is
//! asked while downloads work. It can go once the shared downloader keeps the cause.

use craft_ai_media::links::{self, GuardedResolver};
use repixel_core::DownloadReason;
use std::io::ErrorKind;
use std::net::ToSocketAddrs;
use std::time::Duration;
use ureq::unversioned::transport::DefaultConnector;
use url::Url;

/// How long a site has to connect, and then to answer. Shorter than the downloader's 15 s, which has passed by now.
const PATIENCE: Duration = Duration::from_secs(8);
/// The redirects followed, as many as the downloader does.
const MOST_HOPS: usize = 5;

/// Why the file at `address` cannot be fetched now, and the site where it stops (the address's own, or one it
/// redirects to). `None` when it can: whatever went wrong has passed.
pub(crate) fn obstacle(address: &str, allow_loopback: bool) -> Option<(DownloadReason, String)> {
    let agent = ureq::Agent::with_parts(
        ureq::Agent::config_builder()
            .tls_config(craft_ai_http::tls_config())
            .proxy(craft_ai_http::loopback_proxy())
            .http_status_as_error(false)
            .max_redirects(0)
            .max_redirects_will_error(false)
            .timeout_connect(Some(PATIENCE))
            .timeout_recv_response(Some(PATIENCE))
            .build(),
        DefaultConnector::new(),
        GuardedResolver::new(allow_loopback),
    );
    let mut url = Url::parse(address).ok()?;
    for _ in 0..=MOST_HOPS {
        let site = url.host_str()?.to_owned();
        let proxy = if links::is_loopback(&url) { craft_ai_http::loopback_proxy() } else { craft_ai_http::hosted_proxy() };
        // With a proxy, the proxy looks the name up.
        let proxied = proxy.is_some();
        if !proxied && (site.trim_matches(['[', ']']), url.port_or_known_default()?).to_socket_addrs().is_err() {
            return Some((DownloadReason::SiteNotFound, site));
        }
        let response = match agent.get(url.as_str()).config().proxy(proxy).build().header("Range", "bytes=0-0").call() {
            Ok(response) => response,
            Err(error) => return Some((reason(&error, proxied), site)),
        };
        match response.status().as_u16() {
            200..=299 => return None,
            300..=399 => {
                let location = response.headers().get("location").and_then(|v| v.to_str().ok()).unwrap_or_default();
                match links::redirect_target(&url, location) {
                    Ok(next) => url = next,
                    Err(_) => return Some((DownloadReason::NotServed, site)),
                }
            }
            _ => return Some((DownloadReason::NotServed, site)),
        }
    }
    Some((DownloadReason::NotServed, url.host_str()?.to_owned()))
}

/// What a failed connection means to the person; `proxied`: it went through a proxy.
fn reason(error: &ureq::Error, proxied: bool) -> DownloadReason {
    match error {
        ureq::Error::ConnectProxyFailed(_) | ureq::Error::InvalidProxyUrl => DownloadReason::Proxy,
        ureq::Error::Timeout(_) => DownloadReason::NoAnswer,
        ureq::Error::Io(e) => match e.kind() {
            // The address guard's refusal; one from the system (a firewall's) carries the system's own code.
            ErrorKind::PermissionDenied if e.raw_os_error().is_none() => DownloadReason::Redirected,
            // What rustls reports: a certificate the system does not trust, or no secure connection at all.
            ErrorKind::InvalidData => DownloadReason::NotTrusted,
            _ if proxied => DownloadReason::Proxy,
            ErrorKind::TimedOut => DownloadReason::NoAnswer,
            _ => DownloadReason::Blocked,
        },
        _ if proxied => DownloadReason::Proxy,
        ureq::Error::HostNotFound => DownloadReason::SiteNotFound,
        _ => DownloadReason::Blocked,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A server on this computer that gives each connection to `serve`, and its port.
    fn server(serve: impl Fn(std::net::TcpStream) + Send + 'static) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || listener.incoming().flatten().for_each(serve));
        port
    }

    /// Answers a request with `head` and an empty body.
    fn answering(head: String) -> u16 {
        server(move |mut s| {
            let _ = s.read(&mut [0u8; 2048]);
            let _ = s.write_all(format!("HTTP/1.1 {head}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes());
        })
    }

    /// A port nothing listens on.
    fn closed_port() -> u16 {
        TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
    }

    fn found(address: &str) -> Option<DownloadReason> {
        obstacle(address, true).map(|(reason, _)| reason)
    }

    #[test]
    fn each_obstacle_is_told_apart() {
        assert_eq!(found("https://no-such-site.invalid/m"), Some(DownloadReason::SiteNotFound));
        assert_eq!(found(&format!("https://127.0.0.1:{}/m", closed_port())), Some(DownloadReason::Blocked));
        let cut = server(drop);
        assert_eq!(found(&format!("https://127.0.0.1:{cut}/m")), Some(DownloadReason::Blocked), "cut during the secure handshake");
        // Not a secure connection at all: what answers is not what it says it is.
        let plain = server(|mut s| {
            let _ = s.write_all(b"HTTP/1.1 200 OK\r\n\r\n");
            let _ = s.read(&mut [0u8; 2048]);
        });
        assert_eq!(found(&format!("https://127.0.0.1:{plain}/m")), Some(DownloadReason::NotTrusted));
        assert_eq!(found(&format!("http://127.0.0.1:{}/m", answering("404 Not Found".into()))), Some(DownloadReason::NotServed));
        assert_eq!(found(&format!("http://127.0.0.1:{}/m", answering("206 Partial Content".into()))), None, "it can be fetched now");
    }

    #[test]
    fn a_name_led_to_this_computer_is_told_from_one_that_is_blocked() {
        // `localhost` stands in for a site whose name a VPN, a proxy or an ad blocker answers with its own address.
        let (reason, site) = obstacle(&format!("http://localhost:{}/m", answering("200 OK".into())), false).unwrap();
        assert_eq!((reason, site.as_str()), (DownloadReason::Redirected, "localhost"));
        let firewall = ureq::Error::Io(std::io::Error::from_raw_os_error(if cfg!(windows) { 10013 } else { 13 }));
        assert_eq!(super::reason(&firewall, false), DownloadReason::Blocked);
    }

    #[test]
    fn the_site_named_is_the_one_that_stops_it_after_a_redirect() {
        let first = answering(format!("302 Found\r\nLocation: https://localhost:{}/file", closed_port()));
        assert_eq!(obstacle(&format!("http://127.0.0.1:{first}/m"), true), Some((DownloadReason::Blocked, "localhost".to_owned())));
    }

    #[test]
    fn a_failure_behind_a_proxy_is_the_proxys() {
        let refused = || ureq::Error::Io(std::io::Error::from(ErrorKind::ConnectionRefused));
        assert_eq!(super::reason(&refused(), true), DownloadReason::Proxy);
        assert_eq!(super::reason(&refused(), false), DownloadReason::Blocked);
    }
}
