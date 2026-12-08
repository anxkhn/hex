//! Speech engine NPU strings (General › Speech engine).

/// Columns: Polish, Chinese (Simplified), Japanese, German, Spanish, Ukrainian.
#[rustfmt::skip]
pub(super) const TRANSLATIONS: &[(&str, [&str; 6])] = &[
    ("NPU", ["NPU", "NPU", "NPU", "NPU", "NPU", "NPU"]),
    ("Optimizing for NPU...", ["Optymalizacja dla NPU...", "正在为 NPU 优化...", "NPU向けに最適化中...", "Wird für NPU optimiert...", "Optimizando para NPU...", "Оптимізація для NPU..."]),
];

pub(super) const FRENCH: &[(&str, &str)] = &[
    ("NPU", "NPU"),
    ("Optimizing for NPU...", "Optimisation pour le NPU..."),
];

pub(super) const PORTUGUESE: &[(&str, &str)] = &[
    ("NPU", "NPU"),
    ("Optimizing for NPU...", "Otimizando para NPU..."),
];

pub(super) const RUSSIAN: &[(&str, &str)] = &[
    ("NPU", "NPU"),
    ("Optimizing for NPU...", "Оптимизация для NPU..."),
];

pub(super) const HUNGARIAN: &[(&str, &str)] = &[
    ("NPU", "NPU"),
    ("Optimizing for NPU...", "Optimalizálás NPU-ra..."),
];

pub(super) const TURKISH: &[(&str, &str)] = &[
    ("NPU", "NPU"),
    ("Optimizing for NPU...", "NPU için optimize ediliyor..."),
];
