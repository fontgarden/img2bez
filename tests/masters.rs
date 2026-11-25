// Copyright 2026 the img2bez Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Multi-master end-to-end fixture: `trace_masters` traces several images and
//! returns an interpolation-compatible set (see [`img2bez::compat`]).

use image::{GrayImage, Luma};
use img2bez::{TraceOptions, compat, trace_masters};

/// A dark rectangle on white at `[x0,x1] × [y0,y1]` in a `w × h` image.
fn rect_png(w: u32, h: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> Vec<u8> {
    let mut img = GrayImage::from_pixel(w, h, Luma([255]));
    for y in y0..y1 {
        for x in x0..x1 {
            img.put_pixel(x, y, Luma([0]));
        }
    }
    let mut bytes = Vec::new();
    image::DynamicImage::ImageLuma8(img)
        .write_to(
            &mut std::io::Cursor::new(&mut bytes),
            image::ImageFormat::Png,
        )
        .expect("encode png");
    bytes
}

#[test]
fn trace_masters_returns_a_compatible_set() {
    // Two "weights" of a square: different size and padding.
    let light = rect_png(200, 300, 40, 50, 150, 250);
    let bold = rect_png(240, 320, 30, 40, 200, 280);

    let (outlines, report) =
        trace_masters(&[&light, &bold], &TraceOptions::default())
            .expect("trace_masters");

    assert_eq!(outlines.len(), 2);
    assert!(report.compatible);
    // The returned set must interpolate: same contour/point/kind structure.
    compat::check(&outlines).expect("masters interpolate");
    // Each master keeps its own geometry (different sizes → different bounds).
    assert_ne!(outlines[0].bounds(), outlines[1].bounds());
}

#[cfg(feature = "ufo")]
mod designspace {
    use img2bez::masters::{VerticalZones, create_font, read_masters};

    const ZONES: VerticalZones = VerticalZones {
        units_per_em: 1000.0,
        ascender: 800.0,
        descender: -200.0,
        baseline: 0.0,
        cap_height: 700.0,
        x_height: 500.0,
    };

    #[test]
    fn existing_last_master_is_preserved_before_any_output_is_written() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("Family.designspace");
        let bold = dir.path().join("Family-Bold.ufo");
        norad::Font::new().save(&bold).unwrap();
        let marker = bold.join("original");
        std::fs::write(&marker, "existing work").unwrap();
        let masters = [
            ("Regular".into(), "wght".into(), 400.0),
            ("Bold".into(), "wght".into(), 700.0),
        ];
        let err =
            create_font(&ds, "Family", &masters, &ZONES, false).unwrap_err();
        assert!(err.to_string().contains("Family-Bold.ufo"));
        assert_eq!(std::fs::read_to_string(marker).unwrap(), "existing work");
        assert!(!dir.path().join("Family-Regular.ufo").exists());
        assert!(!ds.exists());
        create_font(&ds, "Family", &masters, &ZONES, true).unwrap();
        assert_eq!(read_masters(&ds).unwrap().len(), 2);
    }

    #[test]
    fn colliding_style_slugs_fail_even_with_force() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("Family.designspace");
        let masters = [
            ("Semi Bold".into(), "wght".into(), 600.0),
            ("SemiBold".into(), "wght".into(), 700.0),
        ];
        assert!(create_font(&ds, "Family", &masters, &ZONES, true).is_err());
        assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    }

    #[test]
    fn layered_source_is_rejected_during_master_discovery() {
        let dir = tempfile::tempdir().unwrap();
        let ds = dir.path().join("Family.designspace");
        std::fs::write(
            &ds,
            r#"<designspace format="5.0"><axes><axis tag="wght" name="Weight" minimum="400" default="400" maximum="700"/></axes><sources>
            <source filename="Family.ufo" stylename="Regular"><location><dimension name="Weight" xvalue="400"/></location></source>
            <source filename="Family.ufo" stylename="Bold" layer="heavy"><location><dimension name="Weight" xvalue="700"/></location></source>
        </sources></designspace>"#,
        )
        .unwrap();
        let err = read_masters(&ds).unwrap_err().to_string();
        assert!(err.contains("heavy"), "{err}");
        assert!(err.contains("Family.ufo"), "{err}");
    }
}
