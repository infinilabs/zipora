//! Raw `libzstd` (`zstd-sys`) entropy-stage workspaces (`huff0` and `FSE` tANS) for `S42-R5`.

#![allow(dead_code)]

use std::ffi::c_void;

unsafe extern "C" {
    fn HUF_isError(code: usize) -> u32;
    fn HUF_compress4X_repeat(
        dst: *mut c_void,
        dst_size: usize,
        src: *const c_void,
        src_size: usize,
        max_symbol_value: u32,
        table_log: u32,
        work_space: *mut c_void,
        wksp_size: usize,
        huf_table: *mut usize,
        repeat: *mut u32,
        flags: i32,
    ) -> usize;
    fn HUF_decompress4X_hufOnly_wksp(
        dctx: *mut u32,
        dst: *mut c_void,
        dst_size: usize,
        c_src: *const c_void,
        c_src_size: usize,
        work_space: *mut c_void,
        wksp_size: usize,
        flags: i32,
    ) -> usize;
    fn HIST_count_wksp(
        count: *mut u32,
        max_symbol_value_ptr: *mut u32,
        src: *const c_void,
        src_size: usize,
        work_space: *mut u32,
        wksp_size: usize,
    ) -> usize;
    fn FSE_isError(code: usize) -> u32;
    fn FSE_optimalTableLog(max_table_log: u32, src_size: usize, max_symbol_value: u32) -> u32;
    fn FSE_normalizeCount(
        normalized_counter: *mut i16,
        table_log: u32,
        count: *const u32,
        src_size: usize,
        max_symbol_value: u32,
        use_low_prob_count: u32,
    ) -> usize;
    fn FSE_writeNCount(
        buffer: *mut c_void,
        buffer_size: usize,
        normalized_counter: *const i16,
        max_symbol_value: u32,
        table_log: u32,
    ) -> usize;
    fn FSE_buildCTable_wksp(
        ct: *mut u32,
        normalized_counter: *const i16,
        max_symbol_value: u32,
        table_log: u32,
        work_space: *mut c_void,
        wksp_size: usize,
    ) -> usize;
    fn FSE_compress_usingCTable(
        dst: *mut c_void,
        dst_capacity: usize,
        src: *const c_void,
        src_size: usize,
        ct: *const u32,
    ) -> usize;
    fn FSE_decompress_wksp_bmi2(
        dst: *mut c_void,
        dst_capacity: usize,
        c_src: *const c_void,
        c_src_size: usize,
        max_log: u32,
        work_space: *mut c_void,
        wksp_size: usize,
        bmi2: i32,
    ) -> usize;
}

pub struct ZstdHuf0Workspace {
    comp_wksp: Vec<u64>,
    ctable: [usize; 258],
    dtable: [u32; 4097],
    decomp_wksp: [u64; 512],
}

impl ZstdHuf0Workspace {
    pub fn new() -> Self {
        let mut dtable = [0u32; 4097];
        dtable[0] = 12 * 0x0100_0001;
        Self {
            comp_wksp: vec![0u64; 2048],
            ctable: [0usize; 258],
            dtable,
            decomp_wksp: [0u64; 512],
        }
    }

    #[inline]
    pub fn compress(&mut self, src: &[u8], dst: &mut [u8]) -> usize {
        let mut repeat: u32 = 0; // HUF_repeat_none
        // SAFETY: All buffers are sized above `HUF_WORKSPACE_SIZE` and `HUF_CTABLE_SIZE_ST(255)`,
        // 8-byte aligned, and `dst` is slice-bounded.
        let written = unsafe {
            HUF_compress4X_repeat(
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                src.as_ptr().cast::<c_void>(),
                src.len(),
                255,
                11,
                self.comp_wksp.as_mut_ptr().cast::<c_void>(),
                self.comp_wksp.len() * std::mem::size_of::<u64>(),
                self.ctable.as_mut_ptr(),
                &mut repeat,
                1, // HUF_flags_bmi2
            )
        };
        assert!(unsafe { HUF_isError(written) } == 0 && written > 0);
        written
    }

    #[inline]
    pub fn decompress(&mut self, c_src: &[u8], dst: &mut [u8]) -> usize {
        self.dtable[0] = 12 * 0x0100_0001;
        // SAFETY: `dtable` has `HUF_DTABLE_SIZE(12) == 4097` words and `decomp_wksp` exceeds
        // `HUF_DECOMPRESS_WORKSPACE_SIZE` (4096 > 2560 bytes).
        let decoded = unsafe {
            HUF_decompress4X_hufOnly_wksp(
                self.dtable.as_mut_ptr(),
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                c_src.as_ptr().cast::<c_void>(),
                c_src.len(),
                self.decomp_wksp.as_mut_ptr().cast::<c_void>(),
                self.decomp_wksp.len() * std::mem::size_of::<u64>(),
                1, // HUF_flags_bmi2
            )
        };
        assert!(unsafe { HUF_isError(decoded) } == 0 && decoded == dst.len());
        decoded
    }
}

pub struct ZstdFseWorkspace {
    hist_wksp: [u32; 1024],
    count: [u32; 256],
    norm: [i16; 256],
    ctable: [u32; 4096],
    ctable_wksp: [u64; 2048],
    decomp_wksp: [u64; 4096],
}

impl ZstdFseWorkspace {
    pub fn new() -> Self {
        Self {
            hist_wksp: [0u32; 1024],
            count: [0u32; 256],
            norm: [0i16; 256],
            ctable: [0u32; 4096],
            ctable_wksp: [0u64; 2048],
            decomp_wksp: [0u64; 4096],
        }
    }

    #[inline]
    pub fn compress(&mut self, src: &[u8], dst: &mut [u8]) -> usize {
        let mut max_symbol: u32 = 255;
        // SAFETY: Buffers are statically sized above `HIST_WKSP_SIZE_U32`, `FSE_CTABLE_SIZE_U32(12, 255)`,
        // and `FSE_BUILD_CTABLE_WORKSPACE_SIZE(255, 12)`, and `dst` is slice-bounded.
        unsafe {
            let max_count = HIST_count_wksp(
                self.count.as_mut_ptr(),
                &mut max_symbol,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                self.hist_wksp.as_mut_ptr(),
                self.hist_wksp.len() * std::mem::size_of::<u32>(),
            );
            assert!(FSE_isError(max_count) == 0 && max_count < src.len() && max_count > 1);
            let table_log = FSE_optimalTableLog(12, src.len(), max_symbol);
            let norm_log = FSE_normalizeCount(
                self.norm.as_mut_ptr(),
                table_log,
                self.count.as_ptr(),
                src.len(),
                max_symbol,
                1,
            );
            assert!(FSE_isError(norm_log) == 0);
            let h_size = FSE_writeNCount(
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                self.norm.as_ptr(),
                max_symbol,
                norm_log as u32,
            );
            assert!(FSE_isError(h_size) == 0 && h_size < dst.len());
            let build_rc = FSE_buildCTable_wksp(
                self.ctable.as_mut_ptr(),
                self.norm.as_ptr(),
                max_symbol,
                norm_log as u32,
                self.ctable_wksp.as_mut_ptr().cast::<c_void>(),
                self.ctable_wksp.len() * std::mem::size_of::<u64>(),
            );
            assert!(FSE_isError(build_rc) == 0);
            let c_size = FSE_compress_usingCTable(
                dst[h_size..].as_mut_ptr().cast::<c_void>(),
                dst.len() - h_size,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                self.ctable.as_ptr(),
            );
            assert!(FSE_isError(c_size) == 0 && c_size > 0);
            h_size + c_size
        }
    }

    #[inline]
    pub fn decompress(&mut self, c_src: &[u8], dst: &mut [u8]) -> usize {
        // SAFETY: `decomp_wksp` (`16 KiB`, 8-byte aligned) exceeds `FSE_DECOMPRESS_WKSP_SIZE(12, 255)`
        // and `c_src` / `dst` are valid byte slices.
        let decoded = unsafe {
            FSE_decompress_wksp_bmi2(
                dst.as_mut_ptr().cast::<c_void>(),
                dst.len(),
                c_src.as_ptr().cast::<c_void>(),
                c_src.len(),
                12,
                self.decomp_wksp.as_mut_ptr().cast::<c_void>(),
                self.decomp_wksp.len() * std::mem::size_of::<u64>(),
                1,
            )
        };
        assert!(unsafe { FSE_isError(decoded) } == 0 && decoded == dst.len());
        decoded
    }
}
