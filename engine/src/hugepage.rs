use std::collections::TryReserveError;

const PAGE: usize = 64 * 1024;
const HUGE_PAGE: usize = 2 * 1024 * 1024;

fn whole_pages(start: usize, bytes: usize) -> Option<(usize, usize)> {
    let first = start.checked_next_multiple_of(PAGE)?;
    let end = start.checked_add(bytes)? / PAGE * PAGE;
    let len = end.checked_sub(first)?;
    (len >= HUGE_PAGE).then_some((first, len))
}

fn advise<T>(start: *const T, count: usize) {
    let Some((first, len)) = whole_pages(start as usize, count * std::mem::size_of::<T>()) else {
        return;
    };
    #[cfg(target_os = "linux")]
    {
        use std::ffi::{c_int, c_void};
        const MADV_HUGEPAGE: c_int = 14;
        extern "C" {
            fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
        }
        unsafe { madvise(first as *mut c_void, len, MADV_HUGEPAGE) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (first, len);
}

pub fn reserve<T>(count: usize) -> Result<Vec<T>, TryReserveError> {
    let mut items = Vec::new();
    items.try_reserve_exact(count)?;
    advise(items.as_ptr(), count);
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_whole_pages_inside_the_allocation_are_advised() {
        assert_eq!(whole_pages(0, HUGE_PAGE), Some((0, HUGE_PAGE)));
        assert_eq!(
            whole_pages(PAGE + 64, HUGE_PAGE + 2 * PAGE),
            Some((2 * PAGE, HUGE_PAGE + PAGE))
        );
        assert_eq!(whole_pages(64, HUGE_PAGE), None);
        assert_eq!(whole_pages(PAGE, 0), None);
        assert_eq!(whole_pages(usize::MAX - 8, 4), None);
        assert_eq!(whole_pages(PAGE, usize::MAX), None);
    }

    #[test]
    fn advised_range_fits_kernels_with_4k_16k_and_64k_pages() {
        for start in [4096, 3 * 4096 + 16, 5 * 16384, 65536 + 4096] {
            let (first, len) = whole_pages(start, 3 * HUGE_PAGE).expect("large range");
            for page in [4096, 16384, 65536] {
                assert_eq!((first % page, len % page), (0, 0), "{start} {page}");
            }
        }
    }

    #[test]
    fn advised_memory_keeps_its_contents() {
        let data: Vec<u64> = (0..HUGE_PAGE as u64 / 2).collect();
        advise(data.as_ptr(), data.len());
        assert!(data.iter().enumerate().all(|(i, &v)| v == i as u64));
    }

    #[test]
    fn reserved_memory_is_empty_and_does_not_move_while_it_fills() {
        let count = HUGE_PAGE / 2;
        let mut data: Vec<u64> = reserve(count).expect("memory");
        assert!(data.is_empty() && data.capacity() >= count);
        let start = data.as_ptr();
        data.extend(0..count as u64);
        assert_eq!(data.as_ptr(), start);
        assert!(data.iter().enumerate().all(|(i, &v)| v == i as u64));
        assert!(reserve::<u64>(usize::MAX / 8).is_err());
    }
}
