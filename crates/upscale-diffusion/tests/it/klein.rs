//! The dust model's runner against the shared engine contract, with a small synthetic model of the same architecture in
//! the published file's form (GGUF, 4 bits), and against damaged files.

use crate::{Synth, Values, gpu, models_dir, png, psnr, scene, synthetic_vae};
use craft::image_codecs::{ChannelLayout, SampleType, decode};
use craft_ai_core::{CapabilityId, ErrorKind, InputRole, Payload, Request};
use craft_ai_engine::testing::check_runner_paced;
use craft_ai_engine::{LoadedModel, RunContext};
use repixel_upscale_diffusion::{
    EDIT_PARAM, Edit, Instruction, Instructions, KLEIN_CAPABILITY, KLEIN_FILE, KLEIN_TILE, KLEIN_VAE_FILE, KleinRunner, LoadedKlein, Turns,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The toy network's width, the numbers in one of its tokens, and the side of its tile.
const WIDTH: usize = 64;
const PATCH: usize = 128;
const TILE: u32 = 64;

/// ggml's numbers for the types the file uses.
const F32: u32 = 0;
const Q4_0: u32 = 2;
const BF16: u32 = 30;

/// One tensor of a GGUF file: `shape` is `[out, in]`, which the file lists in reverse.
struct Entry {
    name: String,
    shape: Vec<u64>,
    kind: u32,
    bytes: Vec<u8>,
}

/// A GGUF file (version 3) of `entries`, with one metadata entry as the published file has.
fn gguf(entries: &[Entry]) -> Vec<u8> {
    let text = |s: &str| [&(s.len() as u64).to_le_bytes()[..], s.as_bytes()].concat();
    let mut file = [&b"GGUF"[..], &3u32.to_le_bytes(), &(entries.len() as u64).to_le_bytes(), &1u64.to_le_bytes()].concat();
    file.extend([text("general.architecture"), 8u32.to_le_bytes().to_vec(), text("flux")].concat());
    let mut offset = 0u64;
    for e in entries {
        file.extend(text(&e.name));
        file.extend((e.shape.len() as u32).to_le_bytes());
        e.shape.iter().rev().for_each(|d| file.extend(d.to_le_bytes()));
        file.extend(e.kind.to_le_bytes());
        file.extend(offset.to_le_bytes());
        offset += (e.bytes.len() as u64).next_multiple_of(32);
    }
    for e in entries {
        file.resize(file.len().next_multiple_of(32), 0);
        file.extend(&e.bytes);
    }
    file
}

/// The toy network's tensors: one double block and one single block.
struct Toy {
    entries: Vec<Entry>,
    values: Values,
}

impl Toy {
    fn push(&mut self, name: &str, shape: &[usize], kind: u32, bytes: Vec<u8>) {
        self.entries.push(Entry { name: name.to_owned(), shape: shape.iter().map(|d| *d as u64).collect(), kind, bytes });
    }

    /// A 4-bit matrix: random numbers from 0 to 15 at one scale.
    fn q4(&mut self, name: &str, out: usize, input: usize) {
        let mut bytes = Vec::new();
        for _ in 0..out * input / 32 {
            // 2⁻⁶ in half precision: about 1 / √input for numbers of up to 8 either way.
            bytes.extend(0x2400u16.to_le_bytes());
            bytes.extend((0..16).map(|_| ((self.values.next() + 1.0) * 127.0) as u8));
        }
        self.push(name, &[out, input], Q4_0, bytes);
    }

    fn bf16(&mut self, name: &str, out: usize, input: usize, scale: f32) {
        let bytes = (0..out * input).flat_map(|_| ((self.values.next() * scale).to_bits() >> 16).to_le_bytes()[..2].to_vec()).collect();
        self.push(name, &[out, input], BF16, bytes);
    }

    fn ones(&mut self, name: &str, n: usize) {
        self.push(name, &[n], F32, 1f32.to_le_bytes().repeat(n));
    }

    fn new() -> Toy {
        let mut t = Toy { entries: Vec::new(), values: Values(11) };
        t.bf16("img_in.weight", WIDTH, PATCH, 0.1);
        t.bf16("time_in.in_layer.weight", WIDTH, 256, 0.1);
        t.bf16("time_in.out_layer.weight", WIDTH, WIDTH, 0.1);
        t.bf16("double_stream_modulation_img.lin.weight", 6 * WIDTH, WIDTH, 0.1);
        t.bf16("double_stream_modulation_txt.lin.weight", 6 * WIDTH, WIDTH, 0.1);
        t.bf16("single_stream_modulation.lin.weight", 3 * WIDTH, WIDTH, 0.1);
        t.bf16("final_layer.adaLN_modulation.1.weight", 2 * WIDTH, WIDTH, 0.1);
        t.bf16("final_layer.linear.weight", PATCH, WIDTH, 0.1);
        for stream in ["img", "txt"] {
            let p = format!("double_blocks.0.{stream}");
            t.q4(&format!("{p}_attn.qkv.weight"), 3 * WIDTH, WIDTH);
            t.ones(&format!("{p}_attn.norm.query_norm.scale"), 32);
            t.ones(&format!("{p}_attn.norm.key_norm.scale"), 32);
            t.q4(&format!("{p}_attn.proj.weight"), WIDTH, WIDTH);
            t.q4(&format!("{p}_mlp.0.weight"), 4 * WIDTH, WIDTH);
            t.q4(&format!("{p}_mlp.2.weight"), WIDTH, 2 * WIDTH);
        }
        t.q4("single_blocks.0.linear1.weight", 7 * WIDTH, WIDTH);
        t.q4("single_blocks.0.linear2.weight", WIDTH, 3 * WIDTH);
        t.ones("single_blocks.0.norm.query_norm.scale", 32);
        t.ones("single_blocks.0.norm.key_norm.scale", 32);
        t
    }
}

/// The toy model's files in `dir`: the VAE's path, its transformer beside it.
fn model(dir: &Path) -> PathBuf {
    std::fs::write(dir.join(KLEIN_FILE), gguf(&Toy::new().entries)).unwrap();
    let mut vae: Synth = synthetic_vae(32);
    vae.fill("bn.running_mean", &[PATCH], 0.0, candle_core::DType::F32);
    vae.fill("bn.running_var", &[PATCH], 1.0, candle_core::DType::F32);
    let path = dir.join(KLEIN_VAE_FILE);
    vae.save(&path);
    path
}

/// The runner for tiles of [`TILE`], told one of two things, each eight tokens long.
fn runner() -> KleinRunner {
    let mut values = Values(3);
    let mut told = || Instruction::from_tokens((0..8 * WIDTH).map(|_| values.next()).collect());
    KleinRunner::with(Instructions { remove_dust: told(), colorize: told() }, TILE).unwrap()
}

/// The picture `loaded` draws for `request`, as RGB8.
fn drawn_for(loaded: &mut LoadedKlein, request: &Request) -> Vec<u8> {
    let out = loaded.run(request, &RunContext::detached()).unwrap();
    let Payload::Inline { data, .. } = &out[0].payload else { panic!("an inline picture") };
    let picture = decode(data).unwrap();
    assert_eq!(picture.dimensions(), (TILE, TILE));
    picture.convert(ChannelLayout::Rgb, SampleType::U8).into_data()
}

fn request(side: u32) -> Request {
    Request::new(CapabilityId::parse(KLEIN_CAPABILITY).unwrap())
        .with_input(InputRole::Source, Payload::inline("image/png", png(scene(side), side, side)).unwrap())
}

#[test]
fn the_dust_runner_passes_the_shared_engine_conformance_suite() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = model(dir.path());
    let bad = Request::new(CapabilityId::parse(KLEIN_CAPABILITY).unwrap());
    let pace = std::time::Duration::from_millis(50);
    check_runner_paced(Arc::new(runner()), &weights, &request(TILE), &bad, ErrorKind::InvalidRequest, pace).unwrap();
}

#[test]
fn a_tile_comes_back_at_its_size_the_same_every_time_and_other_sizes_are_refused() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut loaded = runner().load_taking_turns(&model(dir.path()), Turns::Off).unwrap();
    let tile = scene(TILE);
    let draw = |tile: &[u8]| loaded.draw_rgb(tile, Edit::RemoveDust).unwrap();
    let drawn = draw(&tile);
    assert_eq!(drawn, draw(&tile), "the noise is always the same");
    assert_ne!(drawn, draw(&vec![90; tile.len()]), "the drawing follows the picture it is given");
    assert_eq!(drawn_for(&mut loaded, &request(TILE)), drawn);
    assert_eq!(loaded.run(&request(TILE / 2), &RunContext::detached()).map(|_| ()).unwrap_err().kind, ErrorKind::InvalidRequest);
}

#[test]
fn a_request_says_which_edit_to_make_and_an_unknown_one_is_refused() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut loaded = runner().load_taking_turns(&model(dir.path()), Turns::Off).unwrap();
    let [dust, color] = [Edit::RemoveDust, Edit::Colorize].map(|e| loaded.draw_rgb(&scene(TILE), e).unwrap());
    assert_ne!(dust, color, "each edit follows its own instruction");
    let asking = |edit: &str| request(TILE).with_param(EDIT_PARAM, edit.into());
    assert_eq!(drawn_for(&mut loaded, &asking(Edit::Colorize.name())), color);
    assert_eq!(drawn_for(&mut loaded, &asking(Edit::RemoveDust.name())), dust, "one edit leaves nothing behind for the next");
    assert_eq!(loaded.run(&asking("paint"), &RunContext::detached()).map(|_| ()).unwrap_err().kind, ErrorKind::InvalidRequest);
}

#[test]
fn taking_turns_on_the_card_draws_the_same_tile() {
    if !gpu() {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let weights = model(dir.path());
    let [kept, turns] = [Turns::Off, Turns::On].map(|t| runner().load_taking_turns(&weights, t).unwrap());
    let draw = |loaded: &LoadedKlein| loaded.draw_rgb(&scene(TILE), Edit::RemoveDust).unwrap();
    let db = psnr(&draw(&turns), &draw(&kept));
    eprintln!("taking turns: {db:.1} dB from everything on the card");
    assert!(db > 45.0, "only rounding may differ: {db:.1} dB");
}

#[test]
fn damaged_and_hostile_gguf_files_are_errors_not_panics() {
    let dir = tempfile::tempdir().unwrap();
    let weights = model(dir.path());
    let transformer = dir.path().join(KLEIN_FILE);
    let good = std::fs::read(&transformer).unwrap();
    let one = |shape: &[u64], kind: u32, bytes: usize| gguf(&[Entry { name: "img_in.weight".into(), shape: shape.to_vec(), kind, bytes: vec![0; bytes] }]);
    let with = |at: usize, bytes: &[u8]| {
        let mut file = good.clone();
        file[at..at + bytes.len()].copy_from_slice(bytes);
        file
    };
    let without = |name: &str| gguf(&Toy::new().entries.into_iter().filter(|e| e.name != name).collect::<Vec<_>>());
    let twice = Toy::new().entries.into_iter().chain(Toy::new().entries).collect::<Vec<_>>();
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("another kind of file", b"not a model file at all".to_vec()),
        ("another version", with(4, &2u32.to_le_bytes())),
        ("more tensors than any file has", with(8, &u64::MAX.to_le_bytes())),
        ("more metadata than any file has", with(16, &u64::MAX.to_le_bytes())),
        ("a name longer than the file", with(24, &u64::MAX.to_le_bytes())),
        ("cut short in the header", good[..100].to_vec()),
        ("cut short in the weights", good[..good.len() - 64].to_vec()),
        ("a shape that overflows", one(&[1 << 40, 1 << 40], F32, 64)),
        ("4-bit rows that are not whole blocks", one(&[2, 33], Q4_0, 64)),
        ("the same tensor twice", gguf(&twice)),
        ("no layer it needs", without("double_blocks.0.txt_attn.proj.weight")),
        ("a valid file of another model", one(&[1, 4], F32, 16)),
    ];
    for (why, bytes) in cases {
        std::fs::write(&transformer, bytes).unwrap();
        assert!(runner().load_taking_turns(&weights, Turns::Off).is_err(), "{why}");
    }
}

/// The least PSNR against the publisher's pipeline (Diffusers, f32, with the same 4-bit weights), in dB. An M5 Pro
/// measures 54 dB; another 4-bit rounding of the same model falls to 36 dB, so a layer done wrong cannot pass.
const MIN_PSNR: f64 = 45.0;

/// The published files, when they are there (`flux.2-klein-4b/` in the folder the other real-model tests read).
#[test]
fn the_published_dust_model_matches_the_publishers_pipeline() {
    let folder = models_dir().join("flux.2-klein-4b");
    let weights = folder.join(KLEIN_VAE_FILE);
    if !weights.is_file() || !folder.join(KLEIN_FILE).is_file() {
        assert_ne!(std::env::var("REPIXEL_MODELS_REQUIRED").as_deref(), Ok("1"), "{} is required but missing", folder.display());
        eprintln!("skipped: {} is not there", folder.display());
        return;
    }
    if !gpu() {
        return;
    }
    let runner = KleinRunner::new().unwrap();
    let model = runner.load_taking_turns(&weights, Turns::for_this_computer()).unwrap();
    let side = KLEIN_TILE as usize;
    let drawn = model.draw_rgb(&scene(KLEIN_TILE), Edit::RemoveDust).unwrap();
    let ours: Vec<u8> = (128..384).flat_map(|y| drawn[(y * side + 128) * 3..(y * side + 384) * 3].to_vec()).collect();
    let theirs = decode(include_bytes!("reference/klein-dust.png")).unwrap().convert(ChannelLayout::Rgb, SampleType::U8).into_data();
    let db = psnr(&ours, &theirs);
    eprintln!("{db:.2} dB from the publisher's pipeline (at least {MIN_PSNR} dB)");
    assert!(db >= MIN_PSNR, "{db:.2} dB");
}
