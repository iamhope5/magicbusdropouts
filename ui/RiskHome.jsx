import React, { useState } from "react";
import { Box, Tabs, Tab, Container, Typography, Paper } from "@mui/material";
import RiskDashboard from "./RiskDashboard";

const API = "http://localhost:8000";

export default function RiskHome() {
  const [tab, setTab] = useState(0);

  const stageInfo = [
    {
      label: "Stage 1: Mobilisation (14-day)",
      description: "Early engagement tracking during the first 14 days after enrollment",
      details: "Measures initial adoption, platform familiarity, and early activity patterns to identify students who fail to engage from day one.",
    },
    {
      label: "Stage 2: Training Week 1–2",
      description: "Training friction and learning performance assessment",
      details: "Detects early training friction through progress velocity, quiz struggles, session quality, and motivation signals - the most critical dropout point.",
    },
    {
      label: "Stage 3: Pre-placement",
      description: "Post-training engagement and placement readiness analysis",
      details: "Evaluates post-completion engagement decline and placement interview readiness, identifying students unlikely to pursue job opportunities.",
    },
  ];

  return (
    <Box sx={{ minHeight: "100vh", backgroundColor: "#F8FAFC" }}>
      {/* Header */}
      <Box sx={{ background: "linear-gradient(135deg, #1E40AF 0%, #1E3A8A 100%)", color: "white", py: 6, mb: 4, boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)" }}>
        <Container maxWidth="lg">
          <Typography variant="h3" gutterBottom sx={{ color: "#FFFFFF", fontSize: "2.2rem", fontWeight: 800 }}>
            🎯 Dropout Risk Assessment
          </Typography>
          <Typography variant="body1" sx={{ color: "rgba(255,255,255,0.95)", maxWidth: "700px", fontWeight: 500, fontSize: "1rem", lineHeight: 1.7 }}>
            Monitor student engagement risk across three critical stages: early mobilisation, training friction, and pre-placement readiness. Identify at-risk students early and enable proactive interventions.
          </Typography>
        </Container>
      </Box>

      <Container maxWidth="lg" sx={{ pb: 4 }}>
        {/* Stage Tabs */}
        <Paper sx={{ boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", mb: 3, borderRadius: "8px" }}>
          <Tabs
            value={tab}
            onChange={(e, v) => setTab(v)}
            sx={{
              "& .MuiTab-root": {
                fontWeight: 600,
                fontSize: "0.9rem",
                textTransform: "none",
                py: 2,
                px: 3,
                color: "#64748B",
              },
              "& .MuiTabs-indicator": {
                backgroundColor: "#1E40AF",
                height: 3,
              },
              "& .MuiTab-root.Mui-selected": {
                color: "#1E40AF",
                fontWeight: 700,
              },
            }}
          >
            {stageInfo.map((stage, idx) => (
              <Tab key={idx} label={stage.label} />
            ))}
          </Tabs>
        </Paper>

        {/* Stage Description */}
        <Box sx={{ mb: 3, p: 3, backgroundColor: "#EFF6FF", borderLeft: "4px solid #1E40AF", borderRadius: "8px" }}>
          <Typography variant="h6" sx={{ color: "#0F172A", fontWeight: 700, mb: 1 }}>
            📌 {stageInfo[tab].label}
          </Typography>
          <Typography variant="body2" sx={{ color: "#334155", fontSize: "0.95rem", mb: 1.5 }}>
            {stageInfo[tab].description}
          </Typography>
          <Typography variant="caption" sx={{ color: "#64748B", display: "block", fontSize: "0.85rem", lineHeight: 1.6 }}>
            <strong>Details:</strong> {stageInfo[tab].details}
          </Typography>
        </Box>

        {/* Dashboard Content */}
        {tab === 0 && (
          <RiskDashboard
            title="Mobilisation Dropout Risk (14-day)"
            apiBase={`${API}/risk/mobilisation`}
            scoreField="mob_dropout_risk_14d"
          />
        )}

        {tab === 1 && (
          <RiskDashboard
            title="Training Week 1–2 Dropout Risk"
            apiBase={`${API}/risk/training`}
            scoreField="train_wk1_2_dropout_risk"
          />
        )}

        {tab === 2 && (
          <RiskDashboard
            title="Pre-placement Dropout Risk"
            apiBase={`${API}/risk/preplacement`}
            scoreField="preplacement_dropout_risk"
          />
        )}
      </Container>
    </Box>
  );
}
