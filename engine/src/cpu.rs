use std::io::{self, Write};
use std::process;

pub const UNSUPPORTED_CPU_EXIT_CODE: i32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    Sse3,
    Ssse3,
    Sse41,
    Sse42,
    Popcnt,
    Cmpxchg16b,
    Avx,
    Avx2,
    Bmi1,
    Bmi2,
    Fma,
    F16c,
    Lzcnt,
    Movbe,
    Xsave,
    Avx512f,
    Avx512cd,
    Avx512bw,
    Avx512dq,
    Avx512vl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reg {
    Leaf1Ecx,
    Leaf7Ebx,
    Ext1Ecx,
}

const XCR0_AVX_STATE: u32 = 0x6;
const XCR0_AVX512_STATE: u32 = 0xE6;

impl Feature {
    pub const ALL: [Feature; 20] = [
        Feature::Sse3,
        Feature::Ssse3,
        Feature::Sse41,
        Feature::Sse42,
        Feature::Popcnt,
        Feature::Cmpxchg16b,
        Feature::Avx,
        Feature::Avx2,
        Feature::Bmi1,
        Feature::Bmi2,
        Feature::Fma,
        Feature::F16c,
        Feature::Lzcnt,
        Feature::Movbe,
        Feature::Xsave,
        Feature::Avx512f,
        Feature::Avx512cd,
        Feature::Avx512bw,
        Feature::Avx512dq,
        Feature::Avx512vl,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Feature::Sse3 => "SSE3",
            Feature::Ssse3 => "SSSE3",
            Feature::Sse41 => "SSE4.1",
            Feature::Sse42 => "SSE4.2",
            Feature::Popcnt => "POPCNT",
            Feature::Cmpxchg16b => "CMPXCHG16B",
            Feature::Avx => "AVX",
            Feature::Avx2 => "AVX2",
            Feature::Bmi1 => "BMI1",
            Feature::Bmi2 => "BMI2",
            Feature::Fma => "FMA",
            Feature::F16c => "F16C",
            Feature::Lzcnt => "LZCNT",
            Feature::Movbe => "MOVBE",
            Feature::Xsave => "XSAVE",
            Feature::Avx512f => "AVX-512F",
            Feature::Avx512cd => "AVX-512CD",
            Feature::Avx512bw => "AVX-512BW",
            Feature::Avx512dq => "AVX-512DQ",
            Feature::Avx512vl => "AVX-512VL",
        }
    }

    pub const fn enabled_in_build(self) -> bool {
        match self {
            Feature::Sse3 => cfg!(target_feature = "sse3"),
            Feature::Ssse3 => cfg!(target_feature = "ssse3"),
            Feature::Sse41 => cfg!(target_feature = "sse4.1"),
            Feature::Sse42 => cfg!(target_feature = "sse4.2"),
            Feature::Popcnt => cfg!(target_feature = "popcnt"),
            Feature::Cmpxchg16b => cfg!(target_feature = "cmpxchg16b"),
            Feature::Avx => cfg!(target_feature = "avx"),
            Feature::Avx2 => cfg!(target_feature = "avx2"),
            Feature::Bmi1 => cfg!(target_feature = "bmi1"),
            Feature::Bmi2 => cfg!(target_feature = "bmi2"),
            Feature::Fma => cfg!(target_feature = "fma"),
            Feature::F16c => cfg!(target_feature = "f16c"),
            Feature::Lzcnt => cfg!(target_feature = "lzcnt"),
            Feature::Movbe => cfg!(target_feature = "movbe"),
            Feature::Xsave => cfg!(target_feature = "xsave"),
            Feature::Avx512f => cfg!(target_feature = "avx512f"),
            Feature::Avx512cd => cfg!(target_feature = "avx512cd"),
            Feature::Avx512bw => cfg!(target_feature = "avx512bw"),
            Feature::Avx512dq => cfg!(target_feature = "avx512dq"),
            Feature::Avx512vl => cfg!(target_feature = "avx512vl"),
        }
    }

    const fn location(self) -> (Reg, u32) {
        match self {
            Feature::Sse3 => (Reg::Leaf1Ecx, 0),
            Feature::Ssse3 => (Reg::Leaf1Ecx, 9),
            Feature::Sse41 => (Reg::Leaf1Ecx, 19),
            Feature::Sse42 => (Reg::Leaf1Ecx, 20),
            Feature::Popcnt => (Reg::Leaf1Ecx, 23),
            Feature::Cmpxchg16b => (Reg::Leaf1Ecx, 13),
            Feature::Avx => (Reg::Leaf1Ecx, 28),
            Feature::Avx2 => (Reg::Leaf7Ebx, 5),
            Feature::Bmi1 => (Reg::Leaf7Ebx, 3),
            Feature::Bmi2 => (Reg::Leaf7Ebx, 8),
            Feature::Fma => (Reg::Leaf1Ecx, 12),
            Feature::F16c => (Reg::Leaf1Ecx, 29),
            Feature::Lzcnt => (Reg::Ext1Ecx, 5),
            Feature::Movbe => (Reg::Leaf1Ecx, 22),
            Feature::Xsave => (Reg::Leaf1Ecx, 26),
            Feature::Avx512f => (Reg::Leaf7Ebx, 16),
            Feature::Avx512cd => (Reg::Leaf7Ebx, 28),
            Feature::Avx512bw => (Reg::Leaf7Ebx, 30),
            Feature::Avx512dq => (Reg::Leaf7Ebx, 17),
            Feature::Avx512vl => (Reg::Leaf7Ebx, 31),
        }
    }

    const fn os_state(self) -> u32 {
        match self {
            Feature::Avx | Feature::Avx2 | Feature::Fma | Feature::F16c => XCR0_AVX_STATE,
            Feature::Avx512f
            | Feature::Avx512cd
            | Feature::Avx512bw
            | Feature::Avx512dq
            | Feature::Avx512vl => XCR0_AVX512_STATE,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpuMasks {
    pub leaf1_ecx: u32,
    pub leaf7_ebx: u32,
    pub ext1_ecx: u32,
    pub xcr0: u32,
}

impl CpuMasks {
    pub const NONE: CpuMasks = CpuMasks {
        leaf1_ecx: 0,
        leaf7_ebx: 0,
        ext1_ecx: 0,
        xcr0: 0,
    };

    pub const fn with(self, feature: Feature) -> Self {
        let (reg, n) = feature.location();
        let mut out = self;
        match reg {
            Reg::Leaf1Ecx => out.leaf1_ecx |= 1 << n,
            Reg::Leaf7Ebx => out.leaf7_ebx |= 1 << n,
            Reg::Ext1Ecx => out.ext1_ecx |= 1 << n,
        }
        out.xcr0 |= feature.os_state();
        out
    }

    pub const fn contains(self, feature: Feature) -> bool {
        let (reg, n) = feature.location();
        let word = match reg {
            Reg::Leaf1Ecx => self.leaf1_ecx,
            Reg::Leaf7Ebx => self.leaf7_ebx,
            Reg::Ext1Ecx => self.ext1_ecx,
        };
        (word >> n) & 1 == 1
    }

    pub const fn any(self) -> bool {
        (self.leaf1_ecx | self.leaf7_ebx | self.ext1_ecx | self.xcr0) != 0
    }

    pub const fn required_by_build() -> Self {
        let mut masks = CpuMasks::NONE;
        let mut i = 0;
        while i < Feature::ALL.len() {
            if Feature::ALL[i].enabled_in_build() {
                masks = masks.with(Feature::ALL[i]);
            }
            i += 1;
        }
        masks
    }
}

pub const REQUIRED_BY_BUILD: CpuMasks = CpuMasks::required_by_build();

#[cfg(target_arch = "x86_64")]
pub fn missing_masks(have: CpuMasks, required: CpuMasks) -> CpuMasks {
    let mut out = have;
    unsafe {
        std::arch::asm!(
            "not {a:e}",
            "and {a:e}, {ra:e}",
            "not {b:e}",
            "and {b:e}, {rb:e}",
            "not {c:e}",
            "and {c:e}, {rc:e}",
            "not {d:e}",
            "and {d:e}, {rd:e}",
            a = inout(reg) out.leaf1_ecx,
            b = inout(reg) out.leaf7_ebx,
            c = inout(reg) out.ext1_ecx,
            d = inout(reg) out.xcr0,
            ra = in(reg) required.leaf1_ecx,
            rb = in(reg) required.leaf7_ebx,
            rc = in(reg) required.ext1_ecx,
            rd = in(reg) required.xcr0,
            options(pure, nomem, nostack),
        );
    }
    out
}

#[cfg(not(target_arch = "x86_64"))]
pub fn missing_masks(have: CpuMasks, required: CpuMasks) -> CpuMasks {
    CpuMasks {
        leaf1_ecx: required.leaf1_ecx & !have.leaf1_ecx,
        leaf7_ebx: required.leaf7_ebx & !have.leaf7_ebx,
        ext1_ecx: required.ext1_ecx & !have.ext1_ecx,
        xcr0: required.xcr0 & !have.xcr0,
    }
}

#[cfg(target_arch = "x86_64")]
pub fn read_cpu() -> CpuMasks {
    let leaf1_ecx: u32;
    let leaf7_ebx: u32;
    let ext1_ecx: u32;
    let xcr0: u32;
    unsafe {
        std::arch::asm!(
            "mov r12, rbx",
            "xor r8d, r8d",
            "xor r9d, r9d",
            "xor r10d, r10d",
            "xor r11d, r11d",
            "xor eax, eax",
            "xor ecx, ecx",
            "cpuid",
            "mov r13d, eax",
            "cmp r13d, 1",
            "jb 2f",
            "mov eax, 1",
            "xor ecx, ecx",
            "cpuid",
            "mov r8d, ecx",
            "cmp r13d, 7",
            "jb 2f",
            "mov eax, 7",
            "xor ecx, ecx",
            "cpuid",
            "mov r9d, ebx",
            "2:",
            "mov eax, 0x80000000",
            "xor ecx, ecx",
            "cpuid",
            "cmp eax, 0x80000001",
            "jb 3f",
            "mov eax, 0x80000001",
            "xor ecx, ecx",
            "cpuid",
            "mov r10d, ecx",
            "3:",
            "bt r8d, 27",
            "jnc 4f",
            "xor ecx, ecx",
            "xgetbv",
            "mov r11d, eax",
            "4:",
            "mov rbx, r12",
            out("r8d") leaf1_ecx,
            out("r9d") leaf7_ebx,
            out("r10d") ext1_ecx,
            out("r11d") xcr0,
            out("r12") _,
            out("r13") _,
            out("eax") _,
            out("ecx") _,
            out("edx") _,
            options(nomem, nostack),
        );
    }
    CpuMasks {
        leaf1_ecx,
        leaf7_ebx,
        ext1_ecx,
        xcr0,
    }
}

pub fn first_missing(required: CpuMasks, missing: CpuMasks) -> Option<Feature> {
    let mut i = 0;
    while i < Feature::ALL.len() {
        let feature = Feature::ALL[i];
        if required.contains(feature)
            && (missing.contains(feature) || feature.os_state() & missing.xcr0 != 0)
        {
            return Some(feature);
        }
        i += 1;
    }
    None
}

const UNSUPPORTED_HEAD: &[u8] = b"ArkChess cannot run on this CPU: the build uses ";
const UNSUPPORTED_TAIL: &[u8] = b" instructions, which this CPU lacks (x86-64-v3 builds need AVX2, BMI2 and FMA).\nUse the generic x86-64 build instead, or rebuild with RUSTFLAGS=\"-C target-cpu=x86-64\" cargo build --release.\n";

pub const fn unsupported_parts(missing: Feature) -> [&'static [u8]; 3] {
    [
        UNSUPPORTED_HEAD,
        missing.name().as_bytes(),
        UNSUPPORTED_TAIL,
    ]
}

pub fn write_unsupported<W: Write>(out: &mut W, missing: Feature) -> io::Result<()> {
    for part in unsupported_parts(missing) {
        out.write_all(part)?;
    }
    out.flush()
}

#[cold]
#[inline(never)]
fn exit_unsupported(missing: Feature) -> ! {
    let _ = write_unsupported(&mut io::stderr(), missing);
    process::exit(UNSUPPORTED_CPU_EXIT_CODE);
}

#[cfg(target_arch = "x86_64")]
fn unsupported_feature() -> Option<Feature> {
    let missing = missing_masks(read_cpu(), REQUIRED_BY_BUILD);
    if missing.any() {
        first_missing(REQUIRED_BY_BUILD, missing)
    } else {
        None
    }
}

#[inline(never)]
pub fn ensure_supported() {
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(feature) = unsupported_feature() {
            exit_unsupported(feature);
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_WRITE: usize = 1;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const SYS_EXIT_GROUP: usize = 231;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const EINTR: isize = -4;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const STDERR_FD: i32 = 2;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn raw_write(fd: i32, bytes: &[u8]) -> isize {
    let ret: isize;
    unsafe {
        core::arch::asm!(
            "syscall",
            inlateout("rax") SYS_WRITE as isize => ret,
            in("rdi") fd as isize,
            in("rsi") bytes.as_ptr(),
            in("rdx") bytes.len(),
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    ret
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn raw_write_all(fd: i32, mut bytes: &[u8]) -> bool {
    while !bytes.is_empty() {
        let n = raw_write(fd, bytes);
        if n == EINTR {
            continue;
        }
        if n <= 0 {
            return false;
        }
        bytes = &bytes[(n as usize).min(bytes.len())..];
    }
    true
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn raw_write_unsupported(fd: i32, missing: Feature) -> bool {
    for part in unsupported_parts(missing) {
        if !raw_write_all(fd, part) {
            return false;
        }
    }
    true
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn raw_exit_group(code: i32) -> ! {
    unsafe {
        core::arch::asm!(
            "syscall",
            in("rax") SYS_EXIT_GROUP,
            in("rdi") code as isize,
            options(noreturn, nostack),
        );
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[cold]
#[inline(never)]
fn early_exit_unsupported(missing: Feature) -> ! {
    let _ = raw_write_unsupported(STDERR_FD, missing);
    raw_exit_group(UNSUPPORTED_CPU_EXIT_CODE)
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[used]
#[link_section = ".init_array"]
static EARLY_CPU_CHECK: extern "C" fn() = early_cpu_check;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[inline(never)]
extern "C" fn early_cpu_check() {
    if let Some(feature) = unsupported_feature() {
        early_exit_unsupported(feature);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn masks_of(features: &[Feature]) -> CpuMasks {
        features.iter().fold(CpuMasks::NONE, |m, &f| m.with(f))
    }

    fn check(have: CpuMasks, required: CpuMasks) -> Option<Feature> {
        first_missing(required, missing_masks(have, required))
    }

    const V3: [Feature; 15] = [
        Feature::Sse3,
        Feature::Ssse3,
        Feature::Sse41,
        Feature::Sse42,
        Feature::Popcnt,
        Feature::Cmpxchg16b,
        Feature::Avx,
        Feature::Avx2,
        Feature::Bmi1,
        Feature::Bmi2,
        Feature::Fma,
        Feature::F16c,
        Feature::Lzcnt,
        Feature::Movbe,
        Feature::Xsave,
    ];

    const OSXSAVE: u32 = 1 << 27;

    fn sandy_bridge() -> CpuMasks {
        let mut m = masks_of(&[
            Feature::Sse3,
            Feature::Ssse3,
            Feature::Sse41,
            Feature::Sse42,
            Feature::Popcnt,
            Feature::Cmpxchg16b,
            Feature::Avx,
            Feature::Xsave,
        ]);
        m.leaf1_ecx |= OSXSAVE;
        m.xcr0 = 0x7;
        m
    }

    fn haswell() -> CpuMasks {
        let mut m = masks_of(&V3);
        m.leaf1_ecx |= OSXSAVE;
        m.xcr0 = 0x7;
        m
    }

    #[test]
    fn nothing_missing_when_cpu_has_everything() {
        let all = masks_of(&Feature::ALL);
        assert_eq!(check(all, all), None);
        assert_eq!(check(CpuMasks::NONE, CpuMasks::NONE), None);
        assert_eq!(check(all, CpuMasks::NONE), None);
        assert!(!missing_masks(all, all).any());
    }

    #[test]
    fn reports_first_required_feature_the_cpu_lacks() {
        let required = masks_of(&[Feature::Avx2, Feature::Bmi2, Feature::Fma]);
        let mut have = haswell();
        have.leaf7_ebx &= !(1 << 5);
        assert_eq!(check(have, required), Some(Feature::Avx2));
        let mut have = haswell();
        have.leaf1_ecx &= !(1 << 12);
        assert_eq!(check(have, required), Some(Feature::Fma));
        let mut have = haswell();
        have.leaf7_ebx &= !(1 << 8);
        have.leaf1_ecx &= !(1 << 12);
        assert_eq!(check(have, required), Some(Feature::Bmi2));
        let mut have = haswell();
        have.leaf1_ecx &= !1;
        assert_eq!(check(have, required), None);
    }

    #[test]
    fn old_cpu_without_v3_features_is_rejected_by_v3_build() {
        let v3 = masks_of(&V3);
        assert_eq!(check(sandy_bridge(), v3), Some(Feature::Avx2));
        assert_eq!(check(sandy_bridge(), sandy_bridge()), None);
        assert_eq!(check(sandy_bridge(), CpuMasks::NONE), None);
        assert_eq!(check(haswell(), v3), None);
        assert_eq!(check(CpuMasks::NONE, v3), Some(Feature::Sse3));
        let mut no_lzcnt = haswell();
        no_lzcnt.ext1_ecx = 0;
        assert_eq!(check(no_lzcnt, v3), Some(Feature::Lzcnt));
    }

    #[test]
    fn avx_needs_operating_system_support() {
        let v3 = masks_of(&V3);
        let mut no_os_avx = haswell();
        no_os_avx.xcr0 = 0x3;
        assert_eq!(check(no_os_avx, v3), Some(Feature::Avx));
        assert_eq!(
            check(no_os_avx, masks_of(&[Feature::Bmi2, Feature::Lzcnt])),
            None
        );
        assert_eq!(
            check(no_os_avx, masks_of(&[Feature::Bmi2, Feature::Fma])),
            Some(Feature::Fma)
        );

        let mut avx512 = haswell().with(Feature::Avx512f).with(Feature::Avx512vl);
        avx512.xcr0 = 0xE7;
        let need = masks_of(&[Feature::Avx2, Feature::Avx512f, Feature::Avx512vl]);
        assert_eq!(check(avx512, need), None);
        avx512.xcr0 = 0x7;
        assert_eq!(check(avx512, need), Some(Feature::Avx512f));
        assert_eq!(check(avx512, masks_of(&V3)), None);
    }

    #[test]
    fn build_requirements_follow_target_features() {
        for f in Feature::ALL {
            assert_eq!(
                REQUIRED_BY_BUILD.contains(f),
                f.enabled_in_build(),
                "{:?}",
                f
            );
        }
        assert_eq!(
            Feature::Avx2.enabled_in_build(),
            cfg!(target_feature = "avx2")
        );
        assert_eq!(
            Feature::Bmi2.enabled_in_build(),
            cfg!(target_feature = "bmi2")
        );
        assert_eq!(
            Feature::Fma.enabled_in_build(),
            cfg!(target_feature = "fma")
        );
        if cfg!(target_feature = "avx2") {
            assert_eq!(REQUIRED_BY_BUILD.xcr0 & XCR0_AVX_STATE, XCR0_AVX_STATE);
            for f in [
                Feature::Sse3,
                Feature::Ssse3,
                Feature::Sse41,
                Feature::Sse42,
                Feature::Avx,
            ] {
                assert!(f.enabled_in_build(), "{:?}", f);
            }
        }
        for (i, a) in Feature::ALL.iter().enumerate() {
            for b in &Feature::ALL[i + 1..] {
                assert_ne!(a.name(), b.name());
                assert_ne!(a.location(), b.location());
            }
        }
    }

    #[test]
    fn this_machine_runs_this_build() {
        #[cfg(target_arch = "x86_64")]
        assert_eq!(check(read_cpu(), REQUIRED_BY_BUILD), None);
        ensure_supported();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn read_cpu_matches_std_cpuid_intrinsics() {
        use std::arch::x86_64::{__cpuid_count, _xgetbv};
        let max_leaf = __cpuid_count(0, 0).eax;
        let max_ext = __cpuid_count(0x8000_0000, 0).eax;
        let leaf = |id: u32, max: u32, pick: fn(std::arch::x86_64::CpuidResult) -> u32| {
            if max >= id {
                pick(__cpuid_count(id, 0))
            } else {
                0
            }
        };
        for _ in 0..3 {
            let have = read_cpu();
            assert_eq!(have.leaf1_ecx, leaf(1, max_leaf, |r| r.ecx));
            assert_eq!(have.leaf7_ebx, leaf(7, max_leaf, |r| r.ebx));
            assert_eq!(have.ext1_ecx, leaf(0x8000_0001, max_ext, |r| r.ecx));
            if have.leaf1_ecx & OSXSAVE != 0 {
                assert_eq!(have.xcr0, unsafe { _xgetbv(0) } as u32);
            } else {
                assert_eq!(have.xcr0, 0);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn own_detection_agrees_with_std_on_this_machine() {
        let have = read_cpu();
        let std_says = [
            std::arch::is_x86_feature_detected!("sse3"),
            std::arch::is_x86_feature_detected!("ssse3"),
            std::arch::is_x86_feature_detected!("sse4.1"),
            std::arch::is_x86_feature_detected!("sse4.2"),
            std::arch::is_x86_feature_detected!("popcnt"),
            std::arch::is_x86_feature_detected!("cmpxchg16b"),
            std::arch::is_x86_feature_detected!("avx"),
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("bmi1"),
            std::arch::is_x86_feature_detected!("bmi2"),
            std::arch::is_x86_feature_detected!("fma"),
            std::arch::is_x86_feature_detected!("f16c"),
            std::arch::is_x86_feature_detected!("lzcnt"),
            std::arch::is_x86_feature_detected!("movbe"),
            std::arch::is_x86_feature_detected!("xsave"),
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("avx512cd"),
            std::arch::is_x86_feature_detected!("avx512bw"),
            std::arch::is_x86_feature_detected!("avx512dq"),
            std::arch::is_x86_feature_detected!("avx512vl"),
        ];
        for (f, expected) in Feature::ALL.into_iter().zip(std_says) {
            let present = check(have, CpuMasks::NONE.with(f)).is_none();
            assert_eq!(present, expected, "{:?}", f);
        }
    }

    #[test]
    fn unsupported_message_names_feature_and_fallback() {
        let mut out = Vec::new();
        write_unsupported(&mut out, Feature::Bmi2).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(
            text.contains("uses BMI2 instructions, which this CPU lacks"),
            "{}",
            text
        );
        assert!(
            text.contains("x86-64-v3 builds need AVX2, BMI2 and FMA"),
            "{}",
            text
        );
        assert!(!text.contains("default build"), "{}", text);
        assert!(text.contains("target-cpu=x86-64\""), "{}", text);
        assert!(text.ends_with('\n'));
        assert!(write_unsupported(&mut crate::output::ClosedPipe, Feature::Avx2).is_err());
    }

    #[test]
    fn unsupported_parts_match_written_message_for_every_feature() {
        for f in Feature::ALL {
            let mut written = Vec::new();
            write_unsupported(&mut written, f).unwrap();
            let expected = format!(
                "ArkChess cannot run on this CPU: the build uses {} instructions, which this CPU lacks (x86-64-v3 builds need AVX2, BMI2 and FMA).\nUse the generic x86-64 build instead, or rebuild with RUSTFLAGS=\"-C target-cpu=x86-64\" cargo build --release.\n",
                f.name()
            );
            let parts = unsupported_parts(f);
            assert_eq!(parts[1], f.name().as_bytes(), "{:?}", f);
            assert_eq!(parts.concat(), written, "{:?}", f);
            assert_eq!(written, expected.as_bytes(), "{:?}", f);
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn raw_syscall_write_sends_every_byte_to_a_pipe() {
        use std::io::Read;
        use std::os::fd::AsRawFd;

        for f in Feature::ALL {
            let (mut reader, writer) = std::io::pipe().unwrap();
            assert!(raw_write_unsupported(writer.as_raw_fd(), f), "{:?}", f);
            drop(writer);
            let mut got = Vec::new();
            reader.read_to_end(&mut got).unwrap();
            let mut expected = Vec::new();
            write_unsupported(&mut expected, f).unwrap();
            assert_eq!(got, expected, "{:?}", f);
        }

        let big: Vec<u8> = (0..1_000_003u32).map(|i| (i % 251) as u8).collect();
        let (mut reader, writer) = std::io::pipe().unwrap();
        let drain = std::thread::spawn(move || {
            let mut got = Vec::new();
            reader.read_to_end(&mut got).unwrap();
            got
        });
        assert!(raw_write_all(writer.as_raw_fd(), &big));
        drop(writer);
        assert_eq!(drain.join().unwrap(), big);

        assert!(!raw_write_all(-1, b"x"));
        assert!(raw_write_all(-1, b""));
    }
}
