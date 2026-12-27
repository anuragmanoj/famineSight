use std::io::Write;
use std::process::{Command, Stdio};

use faminesight::JsonValue;

fn run_cli(subcmd: &str, stdin_payload: &str) -> (bool, String, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_faminesight"))
        .arg(subcmd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn faminesight binary");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_payload.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.success(),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

#[test]
fn cli_help_and_error_paths() {
    let (ok, stdout, _) = run_cli("--help", "");
    assert!(ok);
    assert!(stdout.contains("usage: faminesight"));

    let (ok, _, stderr) = run_cli("fuse", "{bad json");
    assert!(!ok);
    let err_json = JsonValue::parse(stderr.trim()).unwrap();
    assert!(err_json.as_object().unwrap().contains_key("error"));

    let policy_bad = r#"{"observations":[{"region":"R1","step":0,"source":"AcledConflict","value":2,"confidence":0.8}],"config":{"policy":{"allow_automated_action":true}}}"#;
    let (ok, _, stderr) = run_cli("forecast", policy_bad);
    assert!(!ok);
    assert!(stderr.contains("advisory policy violation"));
}

#[test]
fn cli_fuse_anomaly_forecast_and_bench_contracts() {
    let obs_payload = r#"{"threads":2,"observations":[
        {"region":"A","step":0,"source":"WfpFoodPrice","value":100,"confidence":0.9},
        {"region":"A","step":1,"source":"WfpFoodPrice","value":115,"confidence":0.9},
        {"region":"A","step":2,"source":"WfpFoodPrice","value":130,"confidence":0.9},
        {"region":"B","step":0,"source":"ChirpsRainfall","value":80,"confidence":0.8},
        {"region":"B","step":1,"source":"ChirpsRainfall","value":50,"confidence":0.8},
        {"region":"B","step":2,"source":"ChirpsRainfall","value":25,"confidence":0.8}
    ]}"#;

    let (ok, out1, err) = run_cli("fuse", obs_payload);
    assert!(ok, "stderr={err}");
    let (ok2, out2, _) = run_cli("fuse", obs_payload);
    assert!(ok2);
    assert_eq!(out1, out2);

    let fuse_json = JsonValue::parse(out1.trim()).unwrap();
    let fuse_obj = fuse_json.as_object().unwrap();
    assert!(fuse_obj["advisory_only"].as_bool().unwrap());
    assert_eq!(fuse_obj["fused"].as_object().unwrap().len(), 2);

    let (ok, fc_out, err) = run_cli("forecast", obs_payload);
    assert!(ok, "stderr={err}");
    let fc_json = JsonValue::parse(fc_out.trim()).unwrap();
    assert!(fc_json.as_object().unwrap()["advisory_only"]
        .as_bool()
        .unwrap());
    assert_eq!(
        fc_json.as_object().unwrap()["forecasts"]
            .as_object()
            .unwrap()
            .len(),
        2
    );

    let anom_payload = r#"{"points":[[0,0],[0.1,0.1],[-0.1,0.1],[0.05,-0.05],[0.02,0.08],[-0.06,-0.04],[8,8]],"config":{"n_trees":40,"sample_size":7,"seed":7}}"#;
    let (ok, an_out, err) = run_cli("anomaly", anom_payload);
    assert!(ok, "stderr={err}");
    let an_json = JsonValue::parse(an_out.trim()).unwrap();
    let scores = an_json.as_object().unwrap()["scores"].as_array().unwrap();
    assert_eq!(scores.len(), 7);
    let outlier = scores[6].as_f64().unwrap();
    for (idx, inlier_val) in scores[..6].iter().enumerate() {
        let inlier = inlier_val.as_f64().unwrap();
        assert!(
            outlier > inlier,
            "expected outlier score ({outlier}) > inlier[{idx}] ({inlier})"
        );
    }

    let (ok, b_out, err) = run_cli("bench", obs_payload);
    assert!(ok, "stderr={err}");
    let b_json = JsonValue::parse(b_out.trim()).unwrap();
    let b_obj = b_json.as_object().unwrap();
    assert_eq!(b_obj["observations"].as_u64().unwrap(), 6);
    assert_eq!(b_obj["regions"].as_u64().unwrap(), 2);
}
