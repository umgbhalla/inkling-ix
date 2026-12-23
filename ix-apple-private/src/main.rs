#![cfg(feature = "private-apple")]

use std::env;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;
use std::path::Path;
use std::ptr;
use std::thread;
use std::time::{Duration, Instant};

type CFTypeRef = *const c_void;
type CFStringRef = *const c_void;
type CFDictionaryRef = *const c_void;
type CFMutableDictionaryRef = *mut c_void;
type CFArrayRef = *const c_void;

const KCF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
const RTLD_LAZY: c_int = 1;

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFStringCreateWithCString(
        alloc: *const c_void,
        c_str: *const c_char,
        encoding: u32,
    ) -> CFStringRef;
    fn CFStringGetCString(
        s: CFStringRef,
        buf: *mut c_char,
        size: isize,
        encoding: u32,
    ) -> u8;
    fn CFDictionaryGetValue(dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
    fn CFArrayGetCount(arr: CFArrayRef) -> isize;
    fn CFArrayGetValueAtIndex(arr: CFArrayRef, idx: isize) -> *const c_void;
    fn CFRelease(cf: *const c_void);
}

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type CopyGroup = unsafe extern "C" fn(CFStringRef, CFStringRef, u64, u64) -> CFMutableDictionaryRef;
type CreateSub = unsafe extern "C" fn(
    *mut c_void,
    CFMutableDictionaryRef,
    *mut CFMutableDictionaryRef,
    u64,
    CFTypeRef,
) -> *mut c_void;
type CreateSamples =
    unsafe extern "C" fn(*mut c_void, CFMutableDictionaryRef, CFTypeRef) -> CFDictionaryRef;
type CreateDelta =
    unsafe extern "C" fn(CFDictionaryRef, CFDictionaryRef, CFTypeRef) -> CFDictionaryRef;
type GetStr = unsafe extern "C" fn(CFDictionaryRef) -> CFStringRef;
type GetFmt = unsafe extern "C" fn(CFDictionaryRef) -> i32;
type SimpleGet = unsafe extern "C" fn(CFDictionaryRef, i32) -> i64;
type StateCount = unsafe extern "C" fn(CFDictionaryRef) -> i32;
type StateName = unsafe extern "C" fn(CFDictionaryRef, i32) -> CFStringRef;
type StateRes = unsafe extern "C" fn(CFDictionaryRef, i32) -> i64;

struct IoReport {
    copy_group: CopyGroup,
    create_sub: CreateSub,
    create_samples: CreateSamples,
    create_delta: CreateDelta,
    get_group: GetStr,
    get_subgroup: GetStr,
    get_name: GetStr,
    get_fmt: GetFmt,
    simple_get: SimpleGet,
    state_count: StateCount,
    state_name: StateName,
    state_res: StateRes,
}

unsafe fn load_fn<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).map_err(|e| e.to_string())?;
    let p = dlsym(handle, c.as_ptr());
    if p.is_null() {
        let err = dlerror();
        let msg = if err.is_null() {
            "missing symbol".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        return Err(format!("{name}: {msg}"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

impl IoReport {
    unsafe fn load() -> Result<Self, String> {
        let path = CString::new("/usr/lib/libIOReport.dylib").unwrap();
        let handle = dlopen(path.as_ptr(), RTLD_LAZY);
        if handle.is_null() {
            return Err("cannot dlopen libIOReport".to_string());
        }
        Ok(Self {
            copy_group: load_fn(handle, "IOReportCopyChannelsInGroup")?,
            create_sub: load_fn(handle, "IOReportCreateSubscription")?,
            create_samples: load_fn(handle, "IOReportCreateSamples")?,
            create_delta: load_fn(handle, "IOReportCreateSamplesDelta")?,
            get_group: load_fn(handle, "IOReportChannelGetGroup")?,
            get_subgroup: load_fn(handle, "IOReportChannelGetSubGroup")?,
            get_name: load_fn(handle, "IOReportChannelGetChannelName")?,
            get_fmt: load_fn(handle, "IOReportChannelGetFormat")?,
            simple_get: load_fn(handle, "IOReportSimpleGetIntegerValue")?,
            state_count: load_fn(handle, "IOReportStateGetCount")?,
            state_name: load_fn(handle, "IOReportStateGetNameForIndex")?,
            state_res: load_fn(handle, "IOReportStateGetResidency")?,
        })
    }
}

fn cfstring_create(s: &str) -> CFStringRef {
    let c = CString::new(s).unwrap();
    unsafe { CFStringCreateWithCString(ptr::null(), c.as_ptr(), KCF_STRING_ENCODING_UTF8) }
}

fn cfstring_to_string(s: CFStringRef) -> Option<String> {
    if s.is_null() {
        return None;
    }
    let mut buf = [0 as c_char; 512];
    let ok = unsafe {
        CFStringGetCString(
            s,
            buf.as_mut_ptr(),
            buf.len() as isize,
            KCF_STRING_ENCODING_UTF8,
        )
    };
    if ok == 0 {
        return None;
    }
    Some(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
}

unsafe fn channels_array(dict: CFDictionaryRef) -> Result<CFArrayRef, String> {
    let key = cfstring_create("IOReportChannels");
    let arr = CFDictionaryGetValue(dict, key);
    CFRelease(key);
    if arr.is_null() {
        return Err("IOReportChannels missing".to_string());
    }
    Ok(arr)
}

unsafe fn state_residency(
    report: &IoReport,
    ch: CFDictionaryRef,
    out: &mut Vec<(String, i64)>,
) {
    let count = (report.state_count)(ch);
    for j in 0..count {
        let name = cfstring_to_string((report.state_name)(ch, j)).unwrap_or_else(|| format!("S{j}"));
        let res = (report.state_res)(ch, j);
        if res > 0 {
            out.push((name, res));
        }
    }
}

unsafe fn find_simple(
    report: &IoReport,
    dict: CFDictionaryRef,
    subgroup_want: &str,
    name_contains: &str,
) -> Option<i64> {
    let arr = channels_array(dict).ok()?;
    let n = CFArrayGetCount(arr);
    for i in 0..n {
        let ch = CFArrayGetValueAtIndex(arr, i);
        if ch.is_null() {
            continue;
        }
        let fmt = (report.get_fmt)(ch);
        if fmt != 1 {
            continue;
        }
        let subgroup = cfstring_to_string((report.get_subgroup)(ch)).unwrap_or_default();
        if subgroup != subgroup_want {
            continue;
        }
        let name = cfstring_to_string((report.get_name)(ch)).unwrap_or_default();
        if name.trim().contains(name_contains) {
            return Some((report.simple_get)(ch, 0));
        }
    }
    None
}

unsafe fn json_states(states: &[(String, i64)]) -> String {
    let total: i64 = states.iter().map(|(_, v)| *v).sum();
    let mut parts = Vec::new();
    if total > 0 {
        for (name, value) in states {
            let pct = 100.0 * (*value as f64) / (total as f64);
            parts.push(format!("\"{}\":{:.1}", name, pct));
        }
    }
    format!("{{{}}}", parts.join(","))
}

unsafe fn run(ready: &Path, stop: &Path, out: &Path) -> Result<(), String> {
    let report = IoReport::load()?;
    let group = cfstring_create("GPU Stats");
    let channels = (report.copy_group)(group, ptr::null(), 0, 0);
    CFRelease(group);
    if channels.is_null() {
        return Err("GPU Stats channels unavailable".to_string());
    }

    let mut subscribed: CFMutableDictionaryRef = ptr::null_mut();
    let sub = (report.create_sub)(
        ptr::null_mut(),
        channels,
        &mut subscribed,
        0,
        ptr::null(),
    );
    if sub.is_null() || subscribed.is_null() {
        return Err("GPU Stats subscription failed".to_string());
    }

    let start = Instant::now();
    let s0 = (report.create_samples)(sub, subscribed, ptr::null());
    if s0.is_null() {
        return Err("baseline sample failed".to_string());
    }
    fs::write(ready, b"ready\n").map_err(|e| e.to_string())?;

    while !stop.exists() {
        thread::sleep(Duration::from_millis(10));
    }
    let end = Instant::now();
    let s1 = (report.create_samples)(sub, subscribed, ptr::null());
    if s1.is_null() {
        return Err("end sample failed".to_string());
    }
    let delta = (report.create_delta)(s0, s1, ptr::null());
    if delta.is_null() {
        return Err("sample delta failed".to_string());
    }

    let mut ph: Vec<(String, i64)> = Vec::new();
    let mut cltm: Vec<(String, i64)> = Vec::new();
    let mut thr_hwpi = 0i64;
    let mut thr_dpe = 0i64;
    let mut thr_misc = 0i64;
    let mut thr_ivdm = 0i64;
    let mut thr_total = 0i64;

    let arr = channels_array(delta)?;
    let n = CFArrayGetCount(arr);
    for i in 0..n {
        let ch = CFArrayGetValueAtIndex(arr, i);
        if ch.is_null() {
            continue;
        }
        let fmt = (report.get_fmt)(ch);
        let subgroup = cfstring_to_string((report.get_subgroup)(ch)).unwrap_or_default();
        let name = cfstring_to_string((report.get_name)(ch)).unwrap_or_default();
        if fmt == 2 {
            if subgroup == "GPU Performance States" && name == "GPUPH" {
                state_residency(&report, ch, &mut ph);
            } else if subgroup == "CLTM-induced GPU Performance States" && name == "GPU_CLTM" {
                state_residency(&report, ch, &mut cltm);
            }
        } else if fmt == 1 && subgroup == "GPU Throttler Counters" {
            let value = (report.simple_get)(ch, 0);
            match name.trim() {
                "Throttle Counter HWPI" => thr_hwpi = value,
                "Throttle Counter DPE" => thr_dpe = value,
                "Throttle Counter Misc" => thr_misc = value,
                "Throttle Counter IVDM" => thr_ivdm = value,
                "Throttle Counter Total" => thr_total = value,
                _ => {}
            }
        }
    }
    let ivdm_max = find_simple(
        &report,
        s1,
        "GPU Throttler Counters",
        "IVDM: Max Throttle Percent",
    )
    .unwrap_or(0);
    let ms = end.duration_since(start).as_millis();
    let json = format!(
        "{{\"v\":1,\"ms\":{},\"ph\":{},\"cltm\":{},\"thr\":{{\"total\":{},\"ivdm\":{},\"hwpi\":{},\"dpe\":{},\"misc\":{}}},\"ivdm_max\":{}}}",
        ms,
        json_states(&ph),
        json_states(&cltm),
        thr_total,
        thr_ivdm,
        thr_hwpi,
        thr_dpe,
        thr_misc,
        ivdm_max
    );
    fs::write(out, format!("{json}\n")).map_err(|e| e.to_string())?;
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: ixpriv-gpuclock READY STOP OUT");
        std::process::exit(2);
    }
    let result = unsafe { run(Path::new(&args[1]), Path::new(&args[2]), Path::new(&args[3])) };
    if let Err(e) = result {
        eprintln!("ixpriv-gpuclock: {e}");
        std::process::exit(1);
    }
}
