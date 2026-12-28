use std::collections::BTreeMap;
use std::io::{self, Read, Write};
use std::process::ExitCode;
use std::time::Instant;

use faminesight::{
    fuse_regions_parallel, run_pipeline, AdvisoryPolicy, DomainError, EngineConfig, Forecast,
    ForecastConfig, FusedState, FusionConfig, IpcPhase, IsolationForest, IsolationForestConfig,
    JsonValue, SignalObservation, SignalSource, SoftmaxForecaster,
};

fn main() -> ExitCode {
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let mut map = BTreeMap::new();
            map.insert("error".to_string(), JsonValue::String(err.to_string()));
            let payload = JsonValue::Object(map)
                .to_json_string()
                .unwrap_or_else(|_| r#"{"error":"serialization failure"}"#.to_string());
            let _ = writeln!(io::stderr(), "{payload}");
            ExitCode::FAILURE
        }
    }
}

const MAX_CLI_INPUT_BYTES: usize = 64 * 1024 * 1024;

fn run_cli() -> Result<(), DomainError> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("--help");
    if matches!(cmd, "--help" | "-h" | "help") {
        let usage = "usage: faminesight <fuse|anomaly|forecast|bench> < input.json\n";
        io::stdout()
            .write_all(usage.as_bytes())
            .map_err(|e| DomainError::IoError(e.to_string()))?;
        return Ok(());
    }

    let mut input = String::new();
    io::stdin()
        .take((MAX_CLI_INPUT_BYTES as u64) + 1)
        .read_to_string(&mut input)
        .map_err(|e| DomainError::IoError(e.to_string()))?;
    if input.len() > MAX_CLI_INPUT_BYTES {
        return Err(DomainError::IoError(format!(
            "stdin payload exceeds maximum allowed size of {MAX_CLI_INPUT_BYTES} bytes"
        )));
    }
    let root = JsonValue::parse(&input)?;
    let obj = root.as_object()?;

    let out = match cmd {
        "fuse" => handle_fuse(obj)?,
        "anomaly" => handle_anomaly(obj)?,
        "forecast" => handle_forecast(obj)?,
        "bench" => handle_bench(obj)?,
        other => {
            return Err(DomainError::JsonError(format!(
                "unknown subcommand `{other}`; expected fuse, anomaly, forecast, or bench"
            )));
        }
    };

    let serialized = out.to_json_string()?;
    let mut stdout = io::stdout().lock();
    stdout
        .write_all(serialized.as_bytes())
        .and_then(|_| stdout.write_all(b"\n"))
        .map_err(|e| DomainError::IoError(e.to_string()))?;
    Ok(())
}

fn parse_observations(val: &JsonValue) -> Result<Vec<SignalObservation>, DomainError> {
    let arr = val.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let obj = item.as_object()?;
        out.push(SignalObservation {
            region: JsonValue::get_req(obj, "region")?.as_str()?.to_string(),
            step: JsonValue::get_req(obj, "step")?.as_u64()?,
            source: SignalSource::parse(JsonValue::get_req(obj, "source")?.as_str()?)?,
            value: JsonValue::get_req(obj, "value")?.as_f64()?,
            confidence: JsonValue::get_req(obj, "confidence")?.as_f64()?,
        });
    }
    Ok(out)
}

fn parse_matrix(val: &JsonValue) -> Result<Vec<Vec<f64>>, DomainError> {
    let rows = val.as_array()?;
    let mut matrix = Vec::with_capacity(rows.len());
    for row in rows {
        let cols = row.as_array()?;
        let mut parsed = Vec::with_capacity(cols.len());
        for c in cols {
            parsed.push(c.as_f64()?);
        }
        matrix.push(parsed);
    }
    Ok(matrix)
}

fn parse_fusion_config(obj: &BTreeMap<String, JsonValue>) -> Result<FusionConfig, DomainError> {
    let mut cfg = FusionConfig::default();
    if let Some(v) = obj.get("process_noise") {
        cfg.process_noise = v.as_f64()?;
    }
    if let Some(v) = obj.get("obs_noise_base") {
        cfg.obs_noise_base = v.as_f64()?;
    }
    if let Some(v) = obj.get("initial_variance") {
        cfg.initial_variance = v.as_f64()?;
    }
    if let Some(v) = obj.get("epsilon") {
        cfg.epsilon = v.as_f64()?;
    }
    if let Some(v) = obj.get("max_timeline_span") {
        cfg.max_timeline_span = v.as_u64()?;
    }
    cfg.validate()?;
    Ok(cfg)
}

fn parse_anomaly_config(
    obj: &BTreeMap<String, JsonValue>,
) -> Result<IsolationForestConfig, DomainError> {
    let mut cfg = IsolationForestConfig::default();
    if let Some(v) = obj.get("n_trees") {
        cfg.n_trees = v.as_usize()?;
    }
    if let Some(v) = obj.get("sample_size") {
        cfg.sample_size = v.as_usize()?;
    }
    if let Some(v) = obj.get("seed") {
        cfg.seed = v.as_u64()?;
    }
    cfg.validate()?;
    Ok(cfg)
}

fn parse_forecast_config(obj: &BTreeMap<String, JsonValue>) -> Result<ForecastConfig, DomainError> {
    let mut cfg = ForecastConfig::default();
    if let Some(v) = obj.get("lag_window") {
        cfg.lag_window = v.as_usize()?;
    }
    if let Some(v) = obj.get("horizon_steps") {
        cfg.horizon_steps =
            u32::try_from(v.as_u64()?).map_err(|_| DomainError::InvalidHorizon(u32::MAX))?;
    }
    if let Some(v) = obj.get("l2_lambda") {
        cfg.l2_lambda = v.as_f64()?;
    }
    if let Some(v) = obj.get("learning_rate") {
        cfg.learning_rate = v.as_f64()?;
    }
    if let Some(v) = obj.get("epochs") {
        cfg.epochs = v.as_usize()?;
    }
    if let Some(v) = obj.get("use_class_weights") {
        cfg.use_class_weights = v.as_bool()?;
    }
    cfg.validate()?;
    Ok(cfg)
}

fn parse_policy_config(obj: &BTreeMap<String, JsonValue>) -> Result<AdvisoryPolicy, DomainError> {
    let mut cfg = AdvisoryPolicy::default();
    if let Some(v) = obj.get("watch_threshold") {
        cfg.watch_threshold = v.as_f64()?;
    }
    if let Some(v) = obj.get("warning_threshold") {
        cfg.warning_threshold = v.as_f64()?;
    }
    if let Some(v) = obj.get("emergency_threshold") {
        cfg.emergency_threshold = v.as_f64()?;
    }
    if let Some(v) = obj.get("catastrophe_threshold") {
        cfg.catastrophe_threshold = v.as_f64()?;
    }
    if let Some(v) = obj.get("severe_ipc_prob_threshold") {
        cfg.severe_ipc_prob_threshold = v.as_f64()?;
    }
    if let Some(v) = obj.get("allow_automated_action") {
        cfg.allow_automated_action = v.as_bool()?;
    }
    if let Some(v) = obj.get("allow_network_dispatch") {
        cfg.allow_network_dispatch = v.as_bool()?;
    }
    cfg.enforce()?;
    Ok(cfg)
}

fn parse_engine_config(obj: &BTreeMap<String, JsonValue>) -> Result<EngineConfig, DomainError> {
    let mut cfg = EngineConfig::default();
    if let Some(t) = obj.get("threads") {
        cfg.threads = t.as_usize()?;
    }
    if let Some(raw_cfg) = obj.get("config") {
        let map = raw_cfg.as_object()?;
        if let Some(f) = map.get("fusion") {
            cfg.fusion = parse_fusion_config(f.as_object()?)?;
        }
        if let Some(a) = map.get("anomaly") {
            cfg.anomaly = parse_anomaly_config(a.as_object()?)?;
        }
        if let Some(fc) = map.get("forecast") {
            cfg.forecast = parse_forecast_config(fc.as_object()?)?;
        }
        if let Some(p) = map.get("policy") {
            cfg.policy = parse_policy_config(p.as_object()?)?;
        }
    }
    cfg.policy.enforce()?;
    Ok(cfg)
}

fn encode_fused_map(fused: &BTreeMap<String, Vec<FusedState>>) -> JsonValue {
    let mut map = BTreeMap::new();
    for (region, states) in fused {
        let items: Vec<JsonValue> = states
            .iter()
            .map(|st| {
                let mut m = BTreeMap::new();
                m.insert("region".to_string(), JsonValue::String(st.region.clone()));
                m.insert("step".to_string(), JsonValue::Number(st.step as f64));
                m.insert(
                    "stress_index".to_string(),
                    JsonValue::Number(st.stress_index),
                );
                m.insert("variance".to_string(), JsonValue::Number(st.variance));
                m.insert(
                    "observations_used".to_string(),
                    JsonValue::Number(st.observations_used as f64),
                );
                m.insert(
                    "missing_sources".to_string(),
                    JsonValue::Number(st.missing_sources as f64),
                );
                JsonValue::Object(m)
            })
            .collect();
        map.insert(region.clone(), JsonValue::Array(items));
    }
    JsonValue::Object(map)
}

fn encode_forecast_map(forecasts: &BTreeMap<String, Forecast>) -> JsonValue {
    let mut map = BTreeMap::new();
    for (region, fc) in forecasts {
        let mut m = BTreeMap::new();
        m.insert("region".to_string(), JsonValue::String(fc.region.clone()));
        m.insert(
            "horizon_steps".to_string(),
            JsonValue::Number(fc.horizon_steps as f64),
        );
        m.insert(
            "ipc_probs".to_string(),
            JsonValue::Array(fc.ipc_probs.iter().map(|&p| JsonValue::Number(p)).collect()),
        );
        m.insert(
            "anomaly_score".to_string(),
            JsonValue::Number(fc.anomaly_score),
        );
        m.insert(
            "alert_level".to_string(),
            JsonValue::String(fc.alert_level.as_str().to_string()),
        );
        map.insert(region.clone(), JsonValue::Object(m));
    }
    JsonValue::Object(map)
}

fn handle_fuse(obj: &BTreeMap<String, JsonValue>) -> Result<JsonValue, DomainError> {
    let obs = parse_observations(JsonValue::get_req(obj, "observations")?)?;
    let threads = obj
        .get("threads")
        .map(JsonValue::as_usize)
        .transpose()?
        .unwrap_or(0);
    let fusion_cfg = match obj.get("config") {
        Some(v) => parse_fusion_config(v.as_object()?)?,
        None => FusionConfig::default(),
    };
    let fused = fuse_regions_parallel(&obs, &fusion_cfg, threads)?;
    let mut out = BTreeMap::new();
    out.insert("advisory_only".to_string(), JsonValue::Bool(true));
    out.insert("fused".to_string(), encode_fused_map(&fused));
    Ok(JsonValue::Object(out))
}

fn handle_anomaly(obj: &BTreeMap<String, JsonValue>) -> Result<JsonValue, DomainError> {
    let points = parse_matrix(JsonValue::get_req(obj, "points")?)?;
    let cfg = match obj.get("config") {
        Some(v) => parse_anomaly_config(v.as_object()?)?,
        None => IsolationForestConfig::default(),
    };
    let query = match obj.get("query") {
        Some(v) => parse_matrix(v)?,
        None => points.clone(),
    };
    let forest = IsolationForest::fit(&points, &cfg)?;
    let scores = forest.score_batch(&query)?;
    let mut out = BTreeMap::new();
    out.insert("advisory_only".to_string(), JsonValue::Bool(true));
    out.insert(
        "scores".to_string(),
        JsonValue::Array(scores.into_iter().map(JsonValue::Number).collect()),
    );
    out.insert(
        "tree_count".to_string(),
        JsonValue::Number(forest.tree_count() as f64),
    );
    out.insert(
        "node_count".to_string(),
        JsonValue::Number(forest.node_count() as f64),
    );
    Ok(JsonValue::Object(out))
}

fn handle_forecast(obj: &BTreeMap<String, JsonValue>) -> Result<JsonValue, DomainError> {
    if obj.contains_key("train_x") {
        let train_x = parse_matrix(JsonValue::get_req(obj, "train_x")?)?;
        let raw_y = JsonValue::get_req(obj, "train_y")?.as_array()?;
        let mut train_y = Vec::with_capacity(raw_y.len());
        for y in raw_y {
            let v = y.as_u64()?;
            let v_u8 = u8::try_from(v).map_err(|_| DomainError::InvalidIpcPhase(u8::MAX))?;
            train_y.push(IpcPhase::try_from_u8(v_u8)?);
        }
        let query_x = parse_matrix(JsonValue::get_req(obj, "query_x")?)?;
        let cfg = match obj.get("config") {
            Some(v) => parse_forecast_config(v.as_object()?)?,
            None => ForecastConfig::default(),
        };
        let model = SoftmaxForecaster::fit(&train_x, &train_y, &cfg)?;
        let mut probs_out = Vec::with_capacity(query_x.len());
        for row in &query_x {
            let p = model.predict_proba(row)?;
            probs_out.push(JsonValue::Array(
                p.iter().map(|&v| JsonValue::Number(v)).collect(),
            ));
        }
        let mut out = BTreeMap::new();
        out.insert("advisory_only".to_string(), JsonValue::Bool(true));
        out.insert("probabilities".to_string(), JsonValue::Array(probs_out));
        return Ok(JsonValue::Object(out));
    }

    let obs = parse_observations(JsonValue::get_req(obj, "observations")?)?;
    let cfg = parse_engine_config(obj)?;
    let res = run_pipeline(&obs, &cfg)?;

    let mut anom = BTreeMap::new();
    for (k, v) in &res.anomaly_scores {
        anom.insert(k.clone(), JsonValue::Number(*v));
    }
    let mut out = BTreeMap::new();
    out.insert(
        "advisory_only".to_string(),
        JsonValue::Bool(res.advisory_only),
    );
    out.insert("fused".to_string(), encode_fused_map(&res.fused));
    out.insert("anomaly_scores".to_string(), JsonValue::Object(anom));
    out.insert("forecasts".to_string(), encode_forecast_map(&res.forecasts));
    Ok(JsonValue::Object(out))
}

fn handle_bench(obj: &BTreeMap<String, JsonValue>) -> Result<JsonValue, DomainError> {
    let obs = parse_observations(JsonValue::get_req(obj, "observations")?)?;
    let cfg = parse_engine_config(obj)?;
    let include_outputs = obj
        .get("include_outputs")
        .map(JsonValue::as_bool)
        .transpose()?
        .unwrap_or(false);

    let start = Instant::now();
    let res = run_pipeline(&obs, &cfg)?;
    let elapsed_s = start.elapsed().as_secs_f64();
    let elapsed_ms = elapsed_s * 1000.0;
    let throughput = if elapsed_s > 0.0 {
        (obs.len() as f64) / elapsed_s
    } else {
        0.0
    };

    let mut out = BTreeMap::new();
    out.insert(
        "advisory_only".to_string(),
        JsonValue::Bool(res.advisory_only),
    );
    out.insert("elapsed_ms".to_string(), JsonValue::Number(elapsed_ms));
    out.insert(
        "observations".to_string(),
        JsonValue::Number(obs.len() as f64),
    );
    out.insert(
        "regions".to_string(),
        JsonValue::Number(res.forecasts.len() as f64),
    );
    out.insert(
        "throughput_obs_per_sec".to_string(),
        JsonValue::Number(throughput),
    );
    out.insert(
        "forecast_count".to_string(),
        JsonValue::Number(res.forecasts.len() as f64),
    );
    if include_outputs {
        let mut anom = BTreeMap::new();
        for (k, v) in &res.anomaly_scores {
            anom.insert(k.clone(), JsonValue::Number(*v));
        }
        out.insert("anomaly_scores".to_string(), JsonValue::Object(anom));
        out.insert("forecasts".to_string(), encode_forecast_map(&res.forecasts));
    }
    Ok(JsonValue::Object(out))
}
