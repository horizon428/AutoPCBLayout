use crate::si_rf::{SiRfFinding, SiRfFindingKind};
use autopcb_compute::{DrcRuleKind, RawDrcViolation, ThermalIrDropResult};
use autopcb_ir::{
    CanonicalBoard, DimensionScores, FabProfile, GridMeta, OverlayFiles, PdnEmcSummary,
    PhysicsSummary, ReviewReport, RiskCategory, RiskItem, RiskSeverity, SuggestedAction,
    WorstIrDrop,
};

/// Synthesizes DRC violations, 2.5D thermal/IR-drop telemetry, SI/RF findings, and M3-T3 PDN/EMC
/// analysis into an AI-friendly, beginner-readable `ReviewReport` with 5-axis health scores.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_review_report(
    board: &CanonicalBoard,
    profile: &FabProfile,
    board_hash: String,
    drc_violations: &[RawDrcViolation],
    thermal_res: Option<&ThermalIrDropResult>,
    si_findings: &[SiRfFinding],
    pdn_emc: Option<&PdnEmcSummary>,
    include_overlay_paths: bool,
) -> ReviewReport {
    let mut risk_items: Vec<RiskItem> = Vec::new();
    let mut next_risk_num = 1u32;

    let mut score_power: i32 = 100;
    let mut score_emc: i32 = 100;
    let mut score_si_rf: i32 = 100;
    let mut score_dfm: i32 = 100;
    let mut score_craft: i32 = 100;

    // 1. Convert DRC / DFM violations into human-readable RiskItems
    for v in drc_violations {
        let id = format!("RISK-{next_risk_num:03}");
        next_risk_num += 1;

        let loc = v.location.to_mm();
        let bbox = [loc[0] - 1.5, loc[1] - 1.5, loc[0] + 1.5, loc[1] + 1.5];

        let (severity, category, penalty, summary_zh, action_id, action_zh) = match v.rule {
            DrcRuleKind::CopperClearance => {
                score_dfm -= 12;
                (
                    RiskSeverity::Critical,
                    RiskCategory::DfmMargin,
                    -12,
                    format!(
                        "坐标 ({:.2}, {:.2})mm 处异网铜皮间距仅 {:.3}mm，低于板厂 `{}` 工艺红线 {:.3}mm，存在短路风险。",
                        loc[0], loc[1], v.actual.to_mm_f64(), profile.name, v.required.to_mm_f64()
                    ),
                    "push_shove_clearance",
                    "自动推挤走线扩大间距至安全裕量以上",
                )
            }
            DrcRuleKind::MinTraceWidth => {
                score_dfm -= 10;
                (
                    RiskSeverity::Critical,
                    RiskCategory::DfmMargin,
                    -10,
                    format!(
                        "走线宽度 {:.3}mm 小于板厂最小工艺要求 {:.3}mm，蚀刻易断线。",
                        v.actual.to_mm_f64(), v.required.to_mm_f64()
                    ),
                    "widen_trace_min",
                    "自动加宽该走线至板厂推荐线宽（≥ 0.15mm）",
                )
            }
            DrcRuleKind::MinViaDrill => {
                score_dfm -= 10;
                (
                    RiskSeverity::Critical,
                    RiskCategory::DfmMargin,
                    -10,
                    format!(
                        "过孔钻径 {:.3}mm 小于免费/常规工艺下限 {:.3}mm，可能触发高额小孔加价或拒单。",
                        v.actual.to_mm_f64(), v.required.to_mm_f64()
                    ),
                    "resize_via_standard",
                    "自动替换为标准 0.3mm / 0.6mm 常规过孔",
                )
            }
            DrcRuleKind::MinViaAnnularRing => {
                score_dfm -= 10;
                (
                    RiskSeverity::Critical,
                    RiskCategory::DfmMargin,
                    -10,
                    format!(
                        "过孔焊环宽度仅 {:.3}mm（要求 ≥ {:.3}mm），钻孔偏心时易破环开路。",
                        v.actual.to_mm_f64(), v.required.to_mm_f64()
                    ),
                    "enlarge_via_pad",
                    "自动增大过孔外径至 ≥ 0.6mm 保证充足孔环",
                )
            }
            DrcRuleKind::HoleToCopper => {
                score_dfm -= 10;
                (
                    RiskSeverity::Critical,
                    RiskCategory::DfmMargin,
                    -10,
                    format!(
                        "钻孔边缘到异网铜皮仅 {:.3}mm（要求 ≥ {:.3}mm），存在钻孔打穿短路隐患。",
                        v.actual.to_mm_f64(), v.required.to_mm_f64()
                    ),
                    "detour_around_hole",
                    "自动绕行钻孔并保留 ≥ 0.3mm 安全间距",
                )
            }
            DrcRuleKind::EdgeClearance => {
                score_dfm -= 8;
                score_craft -= 5;
                (
                    RiskSeverity::High,
                    RiskCategory::DfmMargin,
                    -8,
                    format!(
                        "铜皮距板边仅 {:.3}mm（要求 ≥ {:.3}mm），V-Cut 或铣边时有露铜拉丝风险。",
                        v.actual.to_mm_f64(), v.required.to_mm_f64()
                    ),
                    "retract_from_edge",
                    "自动内缩走线/铜皮至距板边 ≥ 0.4mm",
                )
            }
            DrcRuleKind::RfKeepoutViolation => {
                score_si_rf -= 25;
                score_emc -= 10;
                (
                    RiskSeverity::Critical,
                    RiskCategory::SiAndRf,
                    -25,
                    format!(
                        "坐标 ({:.2}, {:.2})mm 处存在铜皮/走线侵入成品无线模组天线净空区，会严重衰减无线信号距离。",
                        loc[0], loc[1]
                    ),
                    "clear_rf_keepout",
                    "自动移出无线模组净空区内的所有铜皮与走线",
                )
            }
        };

        let mut entities = vec![format!("prim:{}", v.prim_a)];
        if let Some(pb) = v.prim_b {
            entities.push(format!("prim:{pb}"));
        }

        risk_items.push(RiskItem {
            id,
            severity,
            category,
            score_impact: penalty,
            location_mm: loc,
            bbox_mm: bbox,
            affected_entities: entities,
            summary_zh,
            suggested_actions: vec![SuggestedAction {
                action_id: action_id.to_string(),
                label_zh: action_zh.to_string(),
                est_score_gain: (-penalty).min(25) as u8,
            }],
        });
    }

    // 2. Evaluate 2.5D Thermal & IR-Drop Telemetry
    let ambient_temp_c = board.intent.ambient_temp_c.unwrap_or(25.0);
    let mut max_temp_c = ambient_temp_c;
    let mut worst_ir_drop: Option<WorstIrDrop> = None;
    let mut thermal_hard_fail = false;
    let mut ir_hard_fail = false;

    if let Some(tr) = thermal_res {
        max_temp_c = tr.max_temp_c;
        let temp_rise = tr.max_temp_c - ambient_temp_c;

        // Check max IR drop against power rail constraint (default 100 mV)
        let primary_rail = board
            .intent
            .power_rails
            .iter()
            .max_by(|a, b| a.max_current_a.total_cmp(&b.max_current_a));
        let max_drop_limit = primary_rail.map(|r| r.max_ir_drop_mv).unwrap_or(100.0);
        let max_temp_rise_limit = primary_rail.map(|r| r.max_temp_rise_c).unwrap_or(35.0);

        if let Some(rail) = primary_rail {
            worst_ir_drop = Some(WorstIrDrop {
                net: rail.net_name.clone(),
                drop_mv: tr.max_ir_drop_mv,
                current_a: rail.max_current_a,
            });
        }

        if tr.max_ir_drop_mv > max_drop_limit {
            ir_hard_fail = tr.max_ir_drop_mv > max_drop_limit * 1.5;
            let penalty = if ir_hard_fail { -22 } else { -12 };
            score_power += penalty;
            let id = format!("RISK-{next_risk_num:03}");
            next_risk_num += 1;
            let rail_name = primary_rail.map(|r| r.net_name.as_str()).unwrap_or("POWER");
            risk_items.push(RiskItem {
                id,
                severity: if ir_hard_fail {
                    RiskSeverity::High
                } else {
                    RiskSeverity::Medium
                },
                category: RiskCategory::PowerAndThermal,
                score_impact: penalty as i16,
                location_mm: [0.0, 0.0],
                bbox_mm: [0.0, 0.0, 0.0, 0.0],
                affected_entities: vec![format!("net:{rail_name}")],
                summary_zh: format!(
                    "大电流电源网络 `{}` 实测压降 {:.1}mV，超出目标上限 {:.1}mV（铜损焦耳热 {:.2}W）。",
                    rail_name, tr.max_ir_drop_mv, max_drop_limit, tr.total_joule_power_w
                ),
                suggested_actions: vec![
                    SuggestedAction {
                        action_id: "widen_power_pour".into(),
                        label_zh: "将电源主干走线加宽并改为局部大面积铺铜+双面并联过孔".into(),
                        est_score_gain: 18,
                    },
                    SuggestedAction {
                        action_id: "upgrade_2oz_copper".into(),
                        label_zh: "切换为 2oz 厚铜工艺（压降直接减半）".into(),
                        est_score_gain: 20,
                    },
                ],
            });
        }

        if temp_rise > max_temp_rise_limit || tr.max_temp_c > 85.0 {
            thermal_hard_fail = tr.max_temp_c > 105.0;
            let penalty = if thermal_hard_fail { -25 } else { -12 };
            score_power += penalty;
            let id = format!("RISK-{next_risk_num:03}");
            next_risk_num += 1;
            risk_items.push(RiskItem {
                id,
                severity: if thermal_hard_fail {
                    RiskSeverity::Critical
                } else {
                    RiskSeverity::High
                },
                category: RiskCategory::PowerAndThermal,
                score_impact: penalty as i16,
                location_mm: [0.0, 0.0],
                bbox_mm: [0.0, 0.0, 0.0, 0.0],
                affected_entities: vec!["thermal:hotspot".into()],
                summary_zh: format!(
                    "2.5D 电热仿真预测板卡最高温度达 {:.1}℃（温升 +{:.1}℃，环境 {:.0}℃），存在长期热可靠性风险。",
                    tr.max_temp_c, temp_rise, ambient_temp_c
                ),
                suggested_actions: vec![
                    SuggestedAction {
                        action_id: "add_thermal_via_array".into(),
                        label_zh: "在发热器件焊盘下方增加 3x3 / 4x4 散热过孔阵连接底层 GND 大面积散热铜皮".into(),
                        est_score_gain: 20,
                    },
                ],
            });
        }
    }

    // 3. Convert SI / RF / Return-Path findings
    for sf in si_findings {
        let id = format!("RISK-{next_risk_num:03}");
        next_risk_num += 1;

        let (cat, penalty) = match sf.kind {
            SiRfFindingKind::CpwgImpedanceMismatch => {
                let p = if sf.severity_high { -18 } else { -10 };
                score_si_rf += p;
                (RiskCategory::SiAndRf, p)
            }
            SiRfFindingKind::DiffPairSkewExceeded => {
                let p = if sf.severity_high { -15 } else { -8 };
                score_si_rf += p;
                (RiskCategory::SiAndRf, p)
            }
            SiRfFindingKind::ReturnPathSplitCrossing => {
                let p = if sf.severity_high { -18 } else { -10 };
                score_emc += p;
                (RiskCategory::EmcAndReturnPath, p)
            }
        };

        let mut actions = vec![SuggestedAction {
            action_id: "auto_fix_si_rf".into(),
            label_zh: sf.recommended_action_zh.clone(),
            est_score_gain: (-penalty) as u8,
        }];
        if sf.suggest_4l_upgrade {
            actions.push(SuggestedAction {
                action_id: "upgrade_4l".into(),
                label_zh: "切换为标准 4 层板（预计打样 +¥30，获得完整参考地平面与精准 50Ω/90Ω 阻抗）".into(),
                est_score_gain: 22,
            });
        }

        risk_items.push(RiskItem {
            id,
            severity: if sf.severity_high {
                RiskSeverity::High
            } else {
                RiskSeverity::Medium
            },
            category: cat,
            score_impact: penalty as i16,
            location_mm: sf.location_mm,
            bbox_mm: sf.bbox_mm,
            affected_entities: sf.affected_entities.clone(),
            summary_zh: sf.summary_zh.clone(),
            suggested_actions: actions,
        });
    }

    let clamp_u8 = |s: i32| s.clamp(0, 100) as u8;
    let dim = DimensionScores {
        power_and_thermal: clamp_u8(score_power),
        emc_and_return_path: clamp_u8(score_emc),
        si_and_rf: clamp_u8(score_si_rf),
        dfm_margin: clamp_u8(score_dfm),
        layout_craft: clamp_u8(score_craft),
    };

    let overall = ((dim.power_and_thermal as u32 * 25
        + dim.emc_and_return_path as u32 * 20
        + dim.si_and_rf as u32 * 20
        + dim.dfm_margin as u32 * 25
        + dim.layout_craft as u32 * 10)
        / 100) as u8;

    let fab_gate_passed = drc_violations.is_empty() && !thermal_hard_fail && !ir_hard_fail;

    let overlays = thermal_res.filter(|_| include_overlay_paths).map(|tr| OverlayFiles {
        thermal_grid_bin: Some("overlays/thermal_f32.bin".into()),
        ir_drop_grid_bin: Some("overlays/irdrop_f32.bin".into()),
        grid_meta: GridMeta {
            origin_mm: tr.temp_field_c.origin.to_mm(),
            step_mm: tr.temp_field_c.step_nm as f64 / 1_000_000.0,
            nx: tr.temp_field_c.nx,
            ny: tr.temp_field_c.ny,
            layers: tr.temp_field_c.layers,
        },
    });

    ReviewReport {
        schema_version: ReviewReport::CURRENT_SCHEMA_VERSION.to_string(),
        board_hash,
        fab_profile: profile.name.clone(),
        fab_gate_passed,
        overall_score: overall,
        dimension_scores: dim,
        physics_summary: PhysicsSummary {
            max_temp_c,
            ambient_temp_c,
            worst_ir_drop,
            drc_violation_count: drc_violations.len() as u32,
            pdn_emc: pdn_emc.cloned(),
        },
        risk_items,
        overlays,
    }
}
