# Model licensing

Status of every model RePixel offers or considers, as checked on 2026-11-24; rows added or checked later say so. RePixel
offers ten of them as downloads (below). None meets every item of the checklist in
[model-support.md](model-support.md) yet, and the code licence of a repository says nothing on its own about the
weights.

RePixel ships no weights. A person installs a weights file they have (`repixel-cli models install FILE`, or Image →
Install Model… in the app); it is registered with the shared Craft AI client and kept in the shared models folder.

**Downloads from the publisher (decided 2026-11-25 by the repository owner):** RePixel may fetch a model for the
person, at their request, from its publisher's own pinned address, after showing its terms and, where the terms ask
for it, after the person accepts them. The file is checked against its size and SHA-256 and kept in the person's
models folder; RePixel never hosts, mirrors or bundles it. The shared AI client does the same for licence-gated
models (Meta's SAM 3). Ten models are offered this way:
- seven that enlarge: General, Photo, Photo's faster version, Web photo, Art, Text and Fine detail
  ([decision 0007](decisions/0007-upscale-models-downloaded-from-their-publishers.md));
- three that restore: Compression repair, Remove dust and scratches (which also colorizes), and the face model ([Faces](#faces)), which alone
  asks for its terms to be accepted first.

**Development-only use (decided 2026-11-24, ended 2026-11-25 by the repository owner):** `realesr-general-x4v3` was
used only to build and test the runner. Decision 0007 ends that: it is offered as a download from its publisher. It is
still never shipped.

**Web photo (added 2026-11-25):** `4xNomosWebPhoto_RealPLKSR` by Philip Hofmann is the second model, for photos
that were shrunk and recompressed for the web. Its weights are CC-BY-4.0, which is on the Craft allowlist: the
credit to its author is in `NOTICE`, `ATTRIBUTION.md` and the model's name wherever RePixel shows it. It is offered as a download
from its author's repository (decision 0007); its training data's image sources are still not reviewed.

## How each row was checked

- *Code licence*: the SPDX id GitHub reports for the repository (`gh api repos/<owner>/<repo>`), and the
  first lines of its `LICENSE` file where GitHub reports `NOASSERTION`.
- *Weights*: what the upstream release or model card states about the checkpoint itself. "Not stated" means
  the publisher states no separate weight licence; the weights then come with the repository's terms at best,
  and the training data terms still need a maintainer decision.
- Nothing in this table has been reviewed by a lawyer. It is an engineering inventory, not legal advice.

## Candidates

| Model | Repository | Code licence (verified) | Weights licence | Craft allowlist | Decision |
|---|---|---|---|---|---|
| Real-ESRGAN (`RealESRGAN_x4plus`, `RealESRGAN_x2plus`, `RealESRGAN_x4plus_anime_6B`, `realesr-general-x4v3`) | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | Not stated separately; released as `.pth` assets on the repository's GitHub releases (v0.1.0 to v0.2.5.0). Trained on DF2K and OST, which are published for research. | BSD-3-Clause is allowed | `realesr-general-x4v3`: **offered as a download from its publisher** (decision 0007; SRVGGNetCompact, release v0.2.5.0, 4 885 111 bytes, SHA-256 `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292`). `RealESRGAN_x4plus`: offered as the photo model from 2026-11-26 to 2026-11-27 (release v0.1.0, 67 040 989 bytes, SHA-256 `4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1`), **replaced by 4xBHI_dat2_real**; offered again from 2026-11-27 as Photo's faster version, chosen in Preferences (its tool keeps the id `upscale-photo`, so an earlier download still answers). The other two: candidates. |
| 4xNomosWebPhoto_RealPLKSR (RealPLKSR) | [Phips/4xNomosWebPhoto_RealPLKSR](https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR) | No code used: RePixel's own network ([ATTRIBUTION.md](../ATTRIBUTION.md)) | **CC-BY-4.0** (model card), by Philip Hofmann. Trained by him on his Nomos-v2 dataset with degradations for downscaling, JPEG and WebP compression, realistic noise and lens blur; the dataset's image sources are not reviewed here | CC-BY-4.0 is allowed, with credit | **Offered as a download from its author** (decision 0007; training data sources not reviewed; safetensors, revision `49d5da19`, 29 590 440 bytes, SHA-256 `9be0228f98156a100d6636d99b373ed2785b999723f9adc4cca504329ab157f2`) |
| Real-ESRGAN General v3, weak denoise (`realesr-general-wdn-x4v3`) | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | Not stated separately (as `realesr-general-x4v3`) | BSD-3-Clause is allowed | **Offered with the General model's download** (decision 0007): blended with it for the denoise strength (release v0.2.5.0, 4 885 111 bytes, SHA-256 `1641f8c4464b9f097c9fdda5589273713f67cf59f3d909e0bd688f0cee269dca`, computed from the file; GitHub publishes none) |
| Real-ESRGAN Anime v3 (`realesr-animevideov3`, SRVGGNetCompact, 16 layers) | [xinntao/Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) | BSD-3-Clause | Not stated separately; training data not stated | BSD-3-Clause is allowed | **Offered as a download from its publisher** (decision 0007; the art model; release v0.2.5.0, 2 504 012 bytes, SHA-256 `b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d`) |
| 2x_Text2HD v1 (RealPLKSR, 2×) | [starinspace/StarinspaceUpscale](https://github.com/starinspace/StarinspaceUpscale) | No code used: RePixel's own network | **CC-BY-SA-4.0** (README, per model), by asterixcool. 8 000 training images, sources not stated | CC-BY-SA-4.0 is allowed, with credit; weights made from it keep the licence | **Offered as a download from its author** (decision 0007; the text model; `.pth` converted on install; 29 580 290 bytes, SHA-256 `1aeb4f5816fa2fd302a2c8aef49c3252cc14a5e22c4d9359f5c266a823ceb269`) |
| 1xDeJPG_realplksr_otf (RealPLKSR, 1×) | [Phhofm/models](https://github.com/Phhofm/models/releases/tag/1xDeJPG_realplksr_otf) | No code used: RePixel's own network | Release notes say "CC-BY-0.4", which is not a licence; read as **CC-BY-4.0**, which Philip Hofmann's other releases and OpenModelDB state. Worth confirming with him; the same reading covers the web-photo model's release | CC-BY-4.0 is allowed, with credit | **Offered as a download from its author** (decision 0007; compression repair; 29 486 580 bytes, SHA-256 `bfc0b9a1163bf20eb18479e1f4faa0ece1b4d5ce59759be8b843d6ef32d1890f`) |
| 4xBHI_dat2_real (DAT, a transformer, 4×) | [Phhofm/models](https://github.com/Phhofm/models/releases/tag/4xBHI_dat2_real), [Phips/4xBHI_dat2_real](https://huggingface.co/Phips/4xBHI_dat2_real) | No code used: RePixel's own network ([ATTRIBUTION.md](../ATTRIBUTION.md)), from the DAT paper and the author's ONNX export of a sibling model | **CC-BY-4.0** (model card and release), by Philip Hofmann. Trained on his BHI dataset (390 035 tiles) with realistic noise, blur and JPEG/WebP compression, from his 4xNomos2_hq_dat2, itself from the DAT authors' DAT-2 ×4 weights; the image sources are not reviewed here | CC-BY-4.0 is allowed, with credit | **Offered as a download from its author** (decision 0007; the photo model since 2026-11-27; release `4xBHI_dat2_real`, 139 792 588 bytes, SHA-256 `1f651fe8e2b7ad978eee0db9c8de89b7bbfd9d2d671ffababb9baf6e2d5b38f6`) |
| 4xRealWebPhoto_v4_dat2 (DAT, 4×) and its ONNX export | [Phhofm/models](https://github.com/Phhofm/models/releases/tag/4xRealWebPhoto_v4_dat2) | No code used | **CC-BY-4.0** (release notes), by Philip Hofmann | Allowed, with credit | **Tests only**: the DAT network is checked against this export (`4xRealWebPhoto_v4_dat2_fp32_opset17.onnx`, 48 760 847 bytes, SHA-256 `a9a3a909…596589e`; safetensors 139 792 588 bytes, SHA-256 `819047ac…2b7381d`) |
| RealPLKSR pretrained checkpoint (darktable's export) | [darktable-org/upscale-realplksr-onnx](https://huggingface.co/darktable-org/upscale-realplksr-onnx) | MIT for the model files (the darktable tooling is GPL-3.0+ and was not read) | MIT | Allowed | **Tests only**: a second, independent conversion to check RePixel's RealPLKSR network against |
| SwinIR | [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR) | Apache-2.0 | Not checked | Apache-2.0 is allowed | Phase 5 candidate |
| HAT | [XPixelGroup/HAT](https://github.com/XPixelGroup/HAT) | Apache-2.0 | Not checked | Allowed | Phase 5 candidate |
| SPAN | [hongyuanyu/SPAN](https://github.com/hongyuanyu/SPAN) | Apache-2.0 | Not checked | Allowed | Phase 5 candidate |
| NAFNet | [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet) | MIT (GitHub says NOASSERTION; the `LICENSE` file is MIT) | Not checked | Allowed | Phase 5 candidate |
| Restormer | [swz30/Restormer](https://github.com/swz30/Restormer) | MIT | Not checked | Allowed | Phase 5 candidate |
| SCUNet | [cszn/SCUNet](https://github.com/cszn/SCUNet) | Apache-2.0 | Not checked | Allowed | Phase 5 candidate |
| FBCNN | [jiaxi-jiang/FBCNN](https://github.com/jiaxi-jiang/FBCNN) | Apache-2.0 | Not checked | Allowed | Phase 5 candidate |
| GFPGAN (v1.4) | [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN) | Apache-2.0 *except third-party components listed in its LICENSE* (StyleGAN2: NVIDIA, research only; DFDNet: CC BY-NC-SA 4.0) | Not stated. Asked upstream ([TencentARC/GFPGAN#652](https://github.com/TencentARC/GFPGAN/issues/652)), unanswered on 2026-11-25. Trained on FFHQ | Weights: no licence to check against | **Downloaded at the person's request** from TencentARC's release v1.3.4 (`GFPGANv1.4.pth`, 348 632 874 bytes, SHA-256 `e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad`) after they accept its terms; never shipped. See [Faces](#faces) |
| RestoreFormer++ | [wzhouxiff/RestoreFormerPlusPlus](https://github.com/wzhouxiff/RestoreFormerPlusPlus) | Apache-2.0 | Not stated. Asked upstream ([#22](https://github.com/wzhouxiff/RestoreFormerPlusPlus/issues/22)), unanswered on 2026-11-25. Trained on FFHQ | Weights: no licence to check against | Not offered |
| PMRF (blind face restoration) | [ohayonguy/PMRF](https://github.com/ohayonguy/PMRF) | MIT | Not stated (Hugging Face `ohayonguy/PMRF_blind_face_image_restoration`). Trained on FFHQ at 512 px | Weights: no licence to check against | Not offered; also heavy (a 25-step flow on HDiT with neighbourhood attention) |
| GPEN | [yangxy/GPEN](https://github.com/yangxy/GPEN) | "For academic and non-commercial use only" (README) | The public weights are a reduced model "due to commercial issues" | **Not allowed** | **Excluded** |
| 4xFaceUpDAT, 4xFaceUpSharpDAT | [Phips/4xFaceUpDAT](https://huggingface.co/Phips/4xFaceUpDAT) (Philip Hofmann) | No code used | **CC-BY-4.0** (model card). Trained on his "FaceUp" dataset, whose image source is not stated (its predecessor, 4xFFHQDAT, used FFHQ) | Allowed, with credit | Candidate: a 4× upscaler for face crops (DAT, a transformer), not a face-prior restorer. Needs the dataset's source first |
| SeedVR / SeedVR2 | [ByteDance-Seed/SeedVR](https://github.com/ByteDance-Seed/SeedVR) | Apache-2.0 | **Apache-2.0** (SeedVR2-3B model card, checked 2026-11-25). Training data not disclosed | Allowed | Phase 8 (experimental, generative): one-step restoration of whole pictures, faces included. 3B parameters, about 12 GB of GPU memory at 512 px (community measurement) |
| Kandinsky ImageSR 2.0 (one-step diffusion transformer, 3.96 B parameters, with FLUX.1-schnell's VAE; ×1, ×2, ×4) | [kandinskylab/kandinsky-image-sr](https://github.com/kandinskylab/kandinsky-image-sr), [kandinskylab/Kandinsky-ImageSR-2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) | MIT (checked 2026-12-05); not used: RePixel would write its own network from the published architecture | **MIT** for the transformer (model card and README); the bundled VAE is FLUX.1-schnell's, **Apache-2.0**. Training data not described | MIT and Apache-2.0 are allowed | **Offered in the app since 0.1.5** as Fine detail (the tool `upscale-fine-detail`, [design/kandinsky-imagesr.md](design/kandinsky-imagesr.md)); the transformer is converted on install to RePixel's 8-bit file (4 243 530 488 bytes, SHA-256 `563df6aec8b7e305f469a7bc57197b2e29cf0b5afa514cdab69ce0463a90e708`) and the original deleted; revision `44f95143`, transformer 7 929 931 224 bytes, SHA-256 `ec04f8d456b197bb0281d0ea7bb263f096d4ba3899233fa5c2ff8aceea8796af`; VAE 167 666 902 bytes, SHA-256 `f5b59a26851551b67ae1fe58d32e76486e1e812def4696a4bea97f16604d40a3` |
| FLUX.2 [klein] 4B (3.88 B parameters, with its VAE) | [black-forest-labs/FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), 4-bit conversion [unsloth/FLUX.2-klein-4B-GGUF](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) | Diffusers, Apache-2.0: read for the architecture; RePixel's network is its own | **Apache-2.0** (both model cards, checked 2026-12-21; neither asks for an account). Training data not described | Apache-2.0 is allowed | **Offered as a download** to remove dust and scratches and to colorize (the tool `remove-dust`, [design/dust-and-scratches.md](design/dust-and-scratches.md), [design/colorize.md](design/colorize.md)): `flux-2-klein-4b-Q4_0.gguf`, revision `a09d5bb5`, 2 460 394 048 bytes, SHA-256 `d7d4c306c1ad9568a26d33cfd32a35aefdb180ca134e76e40d7acdf04b7e62f5`; VAE `vae/diffusion_pytorch_model.safetensors`, revision `e7b7dc27`, 168 120 878 bytes, SHA-256 `ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04` |
| CodeFormer | [sczhou/CodeFormer](https://github.com/sczhou/CodeFormer) | S-Lab License 1.0: **non-commercial only** | — | **Not allowed** | **Excluded** |
| SUPIR | [Fanghua-Yu/SUPIR](https://github.com/Fanghua-Yu/SUPIR) | SUPIR Software License Agreement (proprietary, SupPixel Pty Ltd) | — | **Not allowed** | **Excluded** |

## Faces

Every face restorer above was trained on **FFHQ**. NVIDIA publishes the dataset (its collection, metadata and crops)
under CC BY-NC-SA 4.0. Each image keeps its own Flickr licence: CC BY 2.0, CC BY-NC 2.0, Public Domain Mark 1.0,
CC0 1.0 or U.S. Government Works, recorded per image in `ffhq-dataset-v2.json`. Whether a model trained on the
collection inherits its non-commercial term is unsettled, and no restorer's publisher has said. So RePixel bundles no
face restorer and none is clean for commercial use.

**GFPGAN v1.4 as a download (2026-11-25).** The face model is offered as a download from TencentARC's own release,
with its terms shown first and accepted by the person (Download Face Model… in the Enhancement panel;
`repixel-cli models terms faces`, then `models download faces --accept-terms`). The terms the person sees say that
the weights carry no licence of their own, that they were trained on a non-commercial collection, that the file
comes from TencentARC for the person's own use, and that commercial use of restored faces is the person's call.
Nothing is downloaded before that acceptance (the engine refuses `models.download` without `accept_terms`). The face
finder, YuNet 2023mar (MIT, OpenCV Zoo), downloads with it from the OpenCV Zoo repository at a pinned commit.

This departs from LightCraft's policy below, which never downloads such files: it is RePixel's owner's decision for
this independent project. If storytold adopts RePixel and wants LightCraft's rule, the face tool's download entry
(`crates/inference/src/feature.rs`) becomes an "add your own file" entry; `models.install` already takes the
checkpoint with the face finder beside it.

A restorer needs a face detector with landmarks, for alignment. Two Craft apps already have one:

| Detector | Used by | Weights licence | Trained on |
|---|---|---|---|
| libfacedetection (YuNet design, about 100 KB) | PhotoCraft (`crates/algo/src/faces.rs`, a Rust port) | BSD-3-Clause | WIDER FACE (flagged in LightCraft for its maintainers) |
| YuNet 2023mar (232 KB) | LightCraft (`lightcraft-faces`, with 5-point alignment) | MIT | WIDER FACE |

Under the shared rules, RePixel should reuse one of these from craft-libs rather than add a third copy. Neither is in
craft-libs yet, so RePixel uses LightCraft's detector (`lightcraft-faces`) at a pinned commit until it moves there
([dependency-compatibility.md](dependency-compatibility.md)).

LightCraft's policy for face models is a Craft precedent:
- Its built-in list holds only models whose terms let the project point at them.
- A person may add any other model file for their own use, after a licence prompt they must accept.
- LightCraft never downloads, hosts or links such files.

## Artifact format

The upstream Real-ESRGAN weights are PyTorch `.pth` files: a zip holding a Python pickle and the raw tensors.
RePixel never runs Python and never executes a pickle. Installing a `.pth` converts it once to safetensors:

1. The file is capped at 128 MiB and read with Candle's pickle reader, a Rust interpreter of the pickle opcodes
   that builds tensors and records references to Python callables without calling them. The `params_ema`
   (else `params`) dictionary is taken.
2. Every tensor name and shape is checked against SRVGGNetCompact (`repixel-upscale-candle`, `Srvgg::from_tensors`);
   anything else is refused and no file is left behind.
3. The tensors are written as `realesr-general-x4v3.safetensors` (atomically: a `.partial` file renamed into
   place) in the shared models folder, `upscale_models/`. At run time only the safetensors file is read.

Validation of the conversion and the network (real weights, `crates/upscale-candle/tests/it`):

| Check | Largest difference (8-bit) |
|---|---|
| Candle (this runner) against rten running LightCraft's pinned ONNX export of the same weights (`09b757ac…`) | 1 |
| Metal against CPU | 1 |
| Tiled (34 px context) against a whole-picture run | 0 |

The ONNX export is an independent conversion by another party, so agreement with it checks both the converter and
the network. It is not a comparison with the upstream PyTorch code, which RePixel does not run.

### The web-photo model

The file is published as safetensors, so nothing is converted: installing it loads it once on the graphics card,
which checks every tensor's name, shape and type against RealPLKSR (`repixel-upscale-burn`, `Kind::RealPlksr`),
then copies it (atomically) to `upscale_models/4xNomosWebPhoto_RealPLKSR.safetensors` and registers it for its own
tool, `upscale-web-photo`. The General model's tool is left as it was.

Validation of the network (`crates/upscale-burn/tests/it`), against darktable's ONNX export of another RealPLKSR
checkpoint (same architecture, fixed 256 × 256 input), run by rten:

| Picture (256 × 256) | Largest difference (8-bit) | Mean difference |
|---|---|---|
| Photo-like (smooth shading, a hard edge, light grain) | 1 | 0.0003 |
| Pure noise | 11, in 0.18% of values (99.8% within 1) | 0.027 |

On noise, a deep network with a group norm in every block amplifies the float rounding difference between the
graphics card and the processor; the photo-like case is the one the test asserts. The group norm averages over the
whole input, so this network's tiles never join exactly: pictures up to 768 × 768 run whole, larger ones are cut
into 768-px tiles blended over 32 px.

LightCraft's open PR [storytold/lightcraft#3493](https://github.com/storytold/lightcraft/pull/3493) pins that ONNX
export on Hugging Face (BSD-3-Clause, 4 871 181 bytes, revision `488e5dda`). If it becomes the shared catalogue
entry, RePixel can read it through the shared rten engine instead of converting the `.pth`.
