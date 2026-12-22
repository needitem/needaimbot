//! BGRA -> RGB conversion for the UDP wire format.
//!
//! Runs in place of the plain staging-texture copy, so dropping the unused
//! alpha byte (25% less data on the wire) does not add a second pass.

#[inline(always)]
fn convert(src: &[u8], dst: &mut [u8]) {
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(3)) {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
    }
}

/// Same code as the portable path, compiled with AVX2 so it auto-vectorizes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convert_avx2(src: &[u8], dst: &mut [u8]) {
    convert(src, dst)
}

/// Convert tightly packed BGRA pixels to RGB.
///
/// `src` must hold whole pixels and `dst` exactly 3 bytes for each of them.
pub fn bgra_to_rgb(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len() % 4, 0, "BGRA source must be whole pixels");
    assert_eq!(dst.len(), src.len() / 4 * 3, "RGB destination size mismatch");

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support was just verified.
        unsafe { convert_avx2(src, dst) };
        return;
    }
    convert(src, dst);
}

#[cfg(test)]
mod tests {
    use super::bgra_to_rgb;

    #[test]
    fn swaps_channels_and_drops_alpha() {
        let mut out = [0u8; 6];
        bgra_to_rgb(&[1, 2, 3, 255, 4, 5, 6, 0], &mut out);
        assert_eq!(out, [3, 2, 1, 6, 5, 4]);
    }

    #[test]
    fn matches_reference_for_every_tail_length() {
        for pixels in 0..200usize {
            let src: Vec<u8> = (0..pixels * 4).map(|i| (i * 31 + 7) as u8).collect();
            let mut out = vec![0u8; pixels * 3];
            bgra_to_rgb(&src, &mut out);
            for p in 0..pixels {
                assert_eq!(out[p * 3..p * 3 + 3], [src[p * 4 + 2], src[p * 4 + 1], src[p * 4]]);
            }
        }
    }

    #[test]
    #[should_panic(expected = "size mismatch")]
    fn rejects_wrong_destination_size() {
        bgra_to_rgb(&[0; 8], &mut [0; 8]);
    }
}
