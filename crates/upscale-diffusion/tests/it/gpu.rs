pub(crate) fn available(allow_software: bool) -> bool {
    let required = std::env::var("REPIXEL_GPU_REQUIRED").as_deref() == Ok("1");
    let answers = ((allow_software && !required) || super::graphics_card().is_some()) && super::graphics_card_answers();
    if required {
        if std::env::var("REPIXEL_APPLE_VULKAN").as_deref() == Ok("1") {
            assert!(super::apple_vulkan(), "Apple Vulkan requested but initialization fell back to the default GPU");
        }
        assert!(answers, "hardware GPU required for this test");
        if cfg!(target_os = "linux") {
            let adapter = super::linux_adapter();
            assert!(adapter.is_some(), "Burn needs a matching hardware adapter");
            if let Some(adapter) = adapter {
                eprintln!("GPU: {} ({:?}, {:?})", adapter.name, adapter.device_type, adapter.backend);
            }
        }
    }
    if !answers && !allow_software {
        eprintln!("skipped: no hardware graphics card answered");
    }
    answers
}
