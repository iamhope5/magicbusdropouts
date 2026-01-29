import React, { useEffect, useState } from "react";
import axios from "axios";
import { Box, Card, CardContent, Typography, Chip, Grid, Stack, Button, Tooltip, Dialog, DialogTitle, DialogContent } from "@mui/material";
import { useParams, useNavigate } from "react-router-dom";
import InfoIcon from "@mui/icons-material/Info";
import ArrowBackIcon from "@mui/icons-material/ArrowBack";

const API = "http://localhost:8000";
const COLORS = { high: "#DC2626", medium: "#D97706", low: "#059669" };

function RiskCard({ title, score, band, description, tooltip }) {
  if (score == null) return null;

  return (
    <Card sx={{ height: "100%", boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", border: "1px solid #E2E8F0", transition: "all 0.2s ease", "&:hover": { transform: "translateY(-2px)", boxShadow: "0 4px 6px -1px rgba(15, 23, 42, 0.1)" } }}>
      <CardContent sx={{ p: 2.5 }}>
        <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 2.5 }}>
          <Typography variant="subtitle1" fontWeight={700} color="#0F172A" sx={{ flex: 1 }}>
            {title}
          </Typography>
          <Tooltip title={tooltip} placement="top" arrow>
            <InfoIcon sx={{ fontSize: 18, color: "#CBD5E1" }} />
          </Tooltip>
        </Box>
        <Stack direction="row" spacing={2} alignItems="center" sx={{ mb: 2 }}>
          <Typography variant="h4" fontWeight={800} color="#0F172A">
            {Number(score).toFixed(3)}
          </Typography>
          {band && (
            <Chip
              label={band.toUpperCase()}
              sx={{ backgroundColor: COLORS[band] || "#64748B", color: "#fff", fontWeight: 700, height: "32px", fontSize: "0.75rem" }}
            />
          )}
        </Stack>
        <Typography sx={{ mt: 1, fontSize: "0.9rem", lineHeight: 1.6 }} color="#475569">
          {description}
        </Typography>
      </CardContent>
    </Card>
  );
}

export default function StudentDetail() {
  const { studentId } = useParams();
  const navigate = useNavigate();
  const [data, setData] = useState(null);

  useEffect(() => {
    async function load() {
      const r = await axios.get(`${API}/risk/student/${studentId}`);
      setData(r.data);
    }
    load();
  }, [studentId]);

  if (!data) return <Box sx={{ p: 3 }}><Typography>Loading...</Typography></Box>;
  if (data.error) return <Box sx={{ p: 3 }}><Typography color="error">Student not found</Typography></Box>;

  const mob = data.mobilisation;
  const trn = data.training;
  const pre = data.preplacement;

  // Calculate overall risk level
  const scores = [mob?.mob_dropout_risk_14d, trn?.train_wk1_2_dropout_risk, pre?.preplacement_dropout_risk].filter(s => s != null);
  const avgScore = scores.length > 0 ? scores.reduce((a, b) => a + b) / scores.length : 0;
  const overallBand = avgScore < 0.4 ? "low" : avgScore < 0.7 ? "medium" : "high";

  return (
    <Box sx={{ minHeight: "100vh", backgroundColor: "#f8f9fa", p: 3 }}>
      <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 3 }}>
        <Button startIcon={<ArrowBackIcon />} onClick={() => navigate("/")} sx={{ color: "#1E40AF", fontWeight: 600 }}>
          Back to Dashboard
        </Button>
        <Box sx={{ flex: 1 }}>
          <Typography variant="h4" fontWeight={700} color="#0F172A">
            Student Risk Assessment
          </Typography>
          <Typography variant="body2" color="#64748B">
            ID: <strong>#{studentId}</strong>
          </Typography>
        </Box>
      </Box>

      {/* Overall Risk Summary */}
      <Card sx={{ mb: 3, boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", border: "1px solid #E2E8F0", background: "linear-gradient(135deg, #1E40AF 0%, #1E3A8A 100%)" }}>
        <CardContent sx={{ p: 3 }}>
          <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", color: "white" }}>
            <Box>
              <Typography variant="overline" sx={{ color: "rgba(255,255,255,0.85)", fontSize: "0.75rem" }}>Overall Risk Assessment</Typography>
              <Typography variant="h3" fontWeight={800} sx={{ color: "white" }}>
                {Number(avgScore).toFixed(3)}
              </Typography>
            </Box>
            <Chip
              label={overallBand.toUpperCase()}
              sx={{
                backgroundColor: COLORS[overallBand] || "#64748B",
                color: "#fff",
                fontWeight: 700,
                fontSize: "0.8rem",
                height: "36px",
              }}
            />
          </Box>
        </CardContent>
      </Card>

      {/* Stage Breakdown */}
      <Typography variant="h6" fontWeight={700} sx={{ mb: 2.5, color: "#0F172A" }}>
        🔍 Risk by Stage
      </Typography>
      <Grid container spacing={2.5} sx={{ mb: 3, flexWrap: "nowrap", alignItems: "stretch" }}>
        <Grid item xs={12} sm={4} md={4}>
          <RiskCard
            title="Stage 1: Mobilisation (14-day)"
            score={mob?.mob_dropout_risk_14d}
            band={mob?.risk_band}
            description="Probability of dropping during initial mobilisation - assesses engagement in the first 14 days after enrollment."
            tooltip="First critical period: does the student get engaged immediately? Low sessions or progress = high dropout risk."
          />
        </Grid>
        <Grid item xs={12} sm={4} md={4}>
          <RiskCard
            title="Stage 2: Training Week 1–2"
            score={trn?.train_wk1_2_dropout_risk}
            band={trn?.risk_band}
            description="Probability of disengaging in Week 3 based on early friction signals - analyzes performance patterns in weeks 1-2."
            tooltip="Training friction period: low quiz scores, completion struggles, or missed sessions in early training predicts dropout in week 3. Key signals: progress velocity, quiz success, session gaps, achievement activity."
          />
        </Grid>
        <Grid item xs={12} sm={4} md={4}>
          <RiskCard
            title="Stage 3: Pre-placement"
            score={pre?.preplacement_dropout_risk}
            band={pre?.risk_band}
            description="Probability of dropping before interviews/placement - evaluates post-training engagement decline."
            tooltip="Critical transition: students who complete training but then disengage are unlikely to pursue job placement opportunities."
          />
        </Grid>
      </Grid>

      {/* Recommended Actions */}
      <Card sx={{ boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", border: "1px solid #E2E8F0" }}>
        <CardContent sx={{ p: 3 }}>
          <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 2.5 }}>
            <Typography variant="h6" fontWeight={700} color="#0F172A">
              🎯 Recommended Actions
            </Typography>
            <Tooltip title="Tailored actions based on the student's risk profile and engagement pattern" placement="top" arrow>
              <InfoIcon sx={{ fontSize: 18, color: "#CBD5E1" }} />
            </Tooltip>
          </Box>
          
          {/* Stage 2 specific insights */}
          {trn && (
            <Box sx={{ backgroundColor: trn.risk_band === "high" ? "#FEE2E2" : trn.risk_band === "medium" ? "#FEF3C7" : "#ECFDF5", p: 2.5, borderRadius: "8px", mb: 2.5, borderLeft: `4px solid ${COLORS[trn.risk_band] || "#64748B"}` }}>
              <Typography variant="subtitle2" fontWeight={700} sx={{ mb: 1, color: "#0F172A" }}>
                📊 Stage 2 Diagnostic
              </Typography>
              {trn.risk_band === "high" && (
                <ul style={{ margin: 0, paddingLeft: "20px", fontSize: "0.85rem", color: "#334155", lineHeight: 1.7 }}>
                  <li>The student's progress appears to have stalled given the 15-day gap since the last session</li>
                  <li>Three failed quizzes indicate possible gaps in understanding or study habits that need to be addressed</li>
                  <li>There may be underlying challenges such as motivation, time management, or external factors impacting performance</li>
                </ul>
              )}
              {trn.risk_band === "medium" && (
                <ul style={{ margin: 0, paddingLeft: "20px", fontSize: "0.85rem", color: "#334155", lineHeight: 1.7 }}>
                  <li>The student is making progress but inconsistently engaging, which may affect steady learning and retention.</li>
                  <li>Monitoring session attendance, quiz scores, and pace through the modules will help identify patterns and areas needing support.</li>
                  <li>Regular motivation calls and adjusting the pacing to better fit the student’s learning style could improve consistency and outcomes.</li>
                </ul>
              )}
              {trn.risk_band === "low" && (
                <ul style={{ margin: 0, paddingLeft: "20px", fontSize: "0.85rem", color: "#334155", lineHeight: 1.7 }}>
                  <li>✅ Strong engagement signals observed</li>
                  <li>Consistent progress, good quiz performance, regular sessions, active achievements</li>
                  <li>Student is on track</li>
                  <li>Recommend: Recognition, advanced challenges, peer mentoring</li>
                </ul>
              )}
            </Box>
          )}
          
          <Stack direction={{ xs: "column", sm: "row" }} spacing={2} sx={{ mb: 2.5 }}>
            {overallBand === "high" && (
              <>
                <Button variant="contained" sx={{ backgroundColor: COLORS.high, color: "#fff", fontWeight: 700, "&:hover": { backgroundColor: "#991B1B" } }}>
                  📞 Schedule Call
                </Button>
                <Button variant="outlined" sx={{ borderColor: COLORS.high, color: COLORS.high, fontWeight: 600 }}>
                  💬 Send Message
                </Button>
              </>
            )}
            {overallBand === "medium" && (
              <>
                <Button variant="contained" sx={{ backgroundColor: COLORS.medium, color: "#fff", fontWeight: 700, "&:hover": { backgroundColor: "#B45309" } }}>
                  👁️ Monitor
                </Button>
                <Button variant="outlined" sx={{ borderColor: COLORS.medium, color: COLORS.medium, fontWeight: 600 }}>
                  💡 Encourage
                </Button>
              </>
            )}
            {overallBand === "low" && (
              <>
                <Button variant="contained" sx={{ backgroundColor: COLORS.low, color: "#fff", fontWeight: 700, "&:hover": { backgroundColor: "#047857" } }}>
                  🎉 Recognize Progress
                </Button>
                <Button variant="outlined" sx={{ borderColor: COLORS.low, color: COLORS.low, fontWeight: 600 }}>
                  📊 Track Success
                </Button>
              </>
            )}
          </Stack>

          {/* Intervention tips */}
          <Box sx={{ backgroundColor: "#EFF6FF", p: 3, borderRadius: "8px", borderLeft: "4px solid #1E40AF" }}>
            <Typography variant="subtitle2" fontWeight={700} sx={{ mb: 1.5, color: "#0F172A" }}>
              💡 Intervention Playbook
            </Typography>
            <ul style={{ margin: 0, paddingLeft: "20px", fontSize: "0.85rem", color: "#334155", lineHeight: 1.8 }}>
              <li><strong>🚨 High Risk:</strong> Daily touchpoints (calls/messages), personalized learning plan, remove barriers</li>
              <li><strong>⚠️ Medium Risk:</strong> Bi-weekly check-ins, celebrate progress, adjust course pace/difficulty</li>
              <li><strong>✅ Low Risk:</strong> Monthly recognition, peer mentoring roles, advanced content access</li>
            </ul>
          </Box>

          <Typography sx={{ mt: 2.5, fontSize: "0.8rem", color: "#94A3B8" }}>
            <strong>Last Updated:</strong> {new Date().toLocaleDateString()} | <strong>Source:</strong> Training Stage 2 engagement
          </Typography>
        </CardContent>
      </Card>
    </Box>
  );
}