//! A graphics card lost while tiles are drawn: the tile ends, and the person is told to restart RePixel. The card is lost
//! in good order here. After a reset by Windows its driver may never answer, which only the GPU layer can notice.

use super::*;
use cubecl_wgpu::{AutoGraphicsApi, RuntimeOptions, WgpuDevice, init_setup};
use std::process::Command;
use std::time::{Duration, Instant};

/// Set in the process that loses its card.
const LOSES_THE_CARD: &str = "REPIXEL_TEST_LOSES_THE_CARD";

/// The card is lost in a process of its own, since the other tests go on using theirs. A tile that waits for a lost card
/// waits forever, so that process gets a limit.
#[test]
fn a_lost_card_ends_the_tile_and_asks_for_a_restart() {
    if std::env::var_os(LOSES_THE_CARD).is_some() {
        return lose_the_card();
    }
    if !gpu() {
        return;
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "lost::a_lost_card_ends_the_tile_and_asks_for_a_restart", "--nocapture"])
        // This child destroys the default device it creates below. An opt-in adapter would survive.
        .env_remove("REPIXEL_APPLE_VULKAN")
        .env(LOSES_THE_CARD, "1")
        .spawn()
        .unwrap();
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > Duration::from_secs(180) {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("a tile still waits for the card that was lost");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(status.success(), "the process that lost its card: {status}");
}

fn lose_the_card() {
    // Opened here, the card Burn uses by default is one this test can reach.
    let card = init_setup::<AutoGraphicsApi>(&WgpuDevice::default(), RuntimeOptions::default()).device;
    let dir = tempfile::tempdir().unwrap();
    let weights = synthetic(dir.path());
    let load = || LoadedDiffusion::load_taking_turns(&weights, true, TransformerEngine::Burn, Turns::On);
    let loaded = load().unwrap();
    let draw = || loaded.upscale_rgb(&scene(16), 16, 4);
    draw().unwrap();
    let losing = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(100));
        card.destroy();
    });
    let failed = loop {
        if let Err(e) = draw() {
            break e;
        }
    };
    losing.join().unwrap();
    for (what, e) in [("the tile", failed), ("the next tile", draw().unwrap_err()), ("the model, loaded again", load().map(|_| ()).unwrap_err())] {
        assert!(e.message.contains("restarted"), "{what}: {}", e.message);
    }
}
