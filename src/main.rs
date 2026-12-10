// SPDX-FileCopyrightText: 2026 Foundation Devices, Inc. <hello@foundation.xyz>
// SPDX-License-Identifier: MIT

mod backup;
#[cfg(test)]
mod cellgen;
mod haller;
mod musig;
mod penlock_ui;
mod scan;
mod single;
mod theme;
mod wallet_ui;

use slint_keyos_platform::app_ui2;

app_ui2!("my-app");

/// Run the `.init_array` constructors, which KeyOS's std doesn't. tract registers its matmul kernels
/// in them (through the vendored `inventory`); without them every model fails with "No matmul found".
#[cfg(keyos)]
fn run_constructors() {
    type Ctor = unsafe extern "C" fn();
    // Defined by lld around the .init_array output section.
    unsafe extern "C" {
        static __init_array_start: [Ctor; 0];
        static __init_array_end: [Ctor; 0];
    }
    unsafe {
        let mut ctor = (&raw const __init_array_start).cast::<Ctor>();
        let end = (&raw const __init_array_end).cast::<Ctor>();
        while ctor < end {
            (*ctor)();
            ctor = ctor.add(1);
        }
    }
}

fn app_main(cx: AppContext, ui: AppWindow) {
    #[cfg(keyos)]
    {
        run_constructors();
        // The Prime's SAMA5D27 (Cortex-A5) has NEON, but tract looks for it in /proc/cpuinfo, which
        // KeyOS doesn't have, and falls back to scalar kernels that are many times slower.
        tract_linalg::knobs::TRACT_CPU_ARM32_NEON.set(Some(true));
    }
    log_server::init_wait(env!("CARGO_CRATE_NAME")).unwrap();
    log::set_max_level(log::LevelFilter::Info);

    theme::init(&ui);
    penlock_ui::init(&cx, &ui);
    wallet_ui::init(&ui);

    ui.global::<Callbacks>().on_dismiss_toast({
        let ui = ui.as_weak();
        move || ui.upgrade().expect("window outlives callbacks").global::<AppState>().set_toast("".into())
    });

    ui.run().expect("UI running");
}
