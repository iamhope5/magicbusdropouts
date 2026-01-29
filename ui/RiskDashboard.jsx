import React, { useEffect, useMemo, useState } from "react";
import axios from "axios";
import { Box, Card, CardContent, Typography, Grid, Chip, Tooltip, IconButton } from "@mui/material";
import { DataGrid } from "@mui/x-data-grid";
import { PieChart, Pie, Cell, Tooltip as RechartsTooltip, ResponsiveContainer } from "recharts";
import { useNavigate } from "react-router-dom";
import InfoIcon from "@mui/icons-material/Info";

const COLORS = { high: "#DC2626", medium: "#D97706", low: "#059669" };

export default function RiskDashboard({ title, apiBase, scoreField }) {
  const [summary, setSummary] = useState(null);
  const [rows, setRows] = useState([]);
  const navigate = useNavigate();

  useEffect(() => {
    async function load() {
      const s = await axios.get(`${apiBase}/summary`);
      setSummary(s.data);

      const r = await axios.get(`${apiBase}/students?limit=500`);
      setRows(r.data);
    }
    load();
  }, [apiBase]);

  const pieData = useMemo(() => {
    if (!summary?.by_band) return [];
    const byBand = summary.by_band || {};
    return ["high", "medium", "low"].map((k) => ({
      name: k,
      value: byBand[k] || 0,
    }));
  }, [summary]);

  const columns = [
    { field: "student_id", headerName: "Student ID", width: 110 },
    {
      field: scoreField,
      headerName: "Risk Score",
      width: 130,
      renderCell: (params) => {
        const value = params.row[scoreField];
        return value !== null && value !== undefined ? Number(value).toFixed(3) : "N/A";
      },
    },
    {
      field: "risk_band",
      headerName: "Band",
      width: 120,
      renderCell: (params) => (
        <Chip
          label={params.value}
          size="small"
          sx={{
            backgroundColor: COLORS[params.value] || "#888",
            color: "#fff",
            fontWeight: 700,
          }}
        />
      ),
    },
    {
      field: "action",
      headerName: "Action",
      width: 140,
      sortable: false,
      renderCell: (params) => (
        <Chip
          label="View"
          clickable
          color="primary"
          onClick={() => navigate(`/student/${params.row.student_id}`)}
        />
      ),
    },
  ];

  return (
      <Box sx={{ p: 0, width: "100%" }}>
      <Box sx={{ display: "flex", alignItems: "center", gap: 1.5, mb: 3 }}>
        <Typography variant="h4" fontWeight={700} color="#0F172A">
          {title}
        </Typography>
        <Tooltip title="Comprehensive risk assessment dashboard showing student dropout predictions and recommended interventions" placement="right">
          <InfoIcon sx={{ fontSize: 20, color: "#94A3B8" }} />
        </Tooltip>
      </Box>      <Grid container spacing={2} sx={{ mb: 3, width: "100%", alignItems: "stretch" }}>
        <Grid item xs={12} md={3} sx={{ display: "flex" }}>
          <Card sx={{ boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", transition: "all 0.2s ease", width: "100%", minWidth: 0, display: "flex", flexDirection: "column", border: "1px solid #E2E8F0", "&:hover": { boxShadow: "0 4px 6px -1px rgba(15, 23, 42, 0.1)", transform: "translateY(-1px)" } }}>
            <CardContent sx={{ p: 2.5, flex: 1 }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1.5 }}>
                <Typography variant="overline" sx={{ fontSize: "0.7rem", fontWeight: 700, letterSpacing: "0.5px", color: "#64748B" }}>Total Students</Typography>
                <Tooltip title="Total number of students assessed in this stage" placement="right">
                  <InfoIcon sx={{ fontSize: 16, color: "#CBD5E1" }} />
                </Tooltip>
              </Box>
              <Typography variant="h3" fontWeight={800} color="#0F172A">
                {summary?.total ?? "—"}
              </Typography>
            </CardContent>
          </Card>
        </Grid>
        {["high", "medium", "low"].map((band) => (
          <Grid item xs={12} md={3} key={band} sx={{ display: "flex" }}>
            <Card sx={{ boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", transition: "all 0.2s ease", width: "100%", minWidth: 0, display: "flex", flexDirection: "column", border: "1px solid #E2E8F0", "&:hover": { boxShadow: "0 4px 6px -1px rgba(15, 23, 42, 0.1)", transform: "translateY(-1px)" } }}>
              <CardContent sx={{ p: 2.5, flex: 1 }}>
                <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 1.5 }}>
                  <Typography variant="overline" sx={{ fontSize: "0.7rem", fontWeight: 700, letterSpacing: "0.5px", color: "#64748B" }}>{band === "high" ? "High Risk" : band === "medium" ? "Medium Risk" : "Low Risk"}</Typography>
                  <Tooltip title={band === "high" ? "Students at HIGH risk - require immediate intervention" : band === "medium" ? "Students at MEDIUM risk - monitor progress closely" : "Students at LOW risk - on track for success"} placement="right">
                    <InfoIcon sx={{ fontSize: 16, color: "#CBD5E1" }} />
                  </Tooltip>
                </Box>
                <Typography variant="h3" fontWeight={800} sx={{ color: COLORS[band] }}>
                  {summary?.by_band?.[band] ?? 0}
                </Typography>
              </CardContent>
            </Card>
          </Grid>
        ))}
      </Grid>
      <Grid container spacing={2} sx={{ width: "100%" }}>
        <Grid item xs={12} md={5}>
          <Card sx={{ height: 480, boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", border: "1px solid #E2E8F0", transition: "all 0.2s ease", "&:hover": { boxShadow: "0 4px 6px -1px rgba(15, 23, 42, 0.1)" } }}>
            <CardContent sx={{ p: 3, height: "100%", display: "flex", flexDirection: "column" }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 2.5 }}>
                <Typography variant="h6" fontWeight={700} color="#0F172A">
                  📊 Risk Distribution
                </Typography>
                <Tooltip title="Pie chart showing student distribution across risk bands" placement="right">
                  <InfoIcon sx={{ fontSize: 16, color: "#CBD5E1" }} />
                </Tooltip>
              </Box>
              <ResponsiveContainer width={400} height={400} minWidth={400} minHeight={400}>
                <PieChart width={400} height={400}>
                  <Pie data={pieData} dataKey="value" nameKey="name" outerRadius={200}>
                    {pieData.map((entry) => (
                      <Cell key={entry.name} fill={COLORS[entry.name]} />
                    ))}
                  </Pie>
                  <RechartsTooltip />
                </PieChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} md={7}>
          <Card sx={{ height: 480, boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)", border: "1px solid #E2E8F0", transition: "all 0.2s ease", "&:hover": { boxShadow: "0 4px 6px -1px rgba(15, 23, 42, 0.1)" } }}>
            <CardContent sx={{ p: 3, height: "100%", display: "flex", flexDirection: "column" }}>
              <Box sx={{ display: "flex", alignItems: "center", gap: 1, mb: 2.5 }}>
                <Typography variant="h6" fontWeight={700} color="#0F172A">
                  👥 Students (Highest Risk First)
                </Typography>
                <Tooltip title="Complete list of students sorted by risk score. Click View for detailed analysis." placement="right">
                  <InfoIcon sx={{ fontSize: 16, color: "#CBD5E1" }} />
                </Tooltip>
              </Box>
              <div style={{ flex: 1, height: 0, width: "100%" }}>
                <DataGrid
                  rows={rows}
                  columns={columns}
                  getRowId={(r) => r.student_id}
                  pageSizeOptions={[10, 25, 50]}
                  initialState={{
                    pagination: { paginationModel: { pageSize: 10, page: 0 } },
                  }}
                  sx={{
                    "& .MuiDataGrid-root": { border: "none" },
                    "& .MuiDataGrid-cell": { borderBottom: "1px solid #f0f0f0" },
                  }}
                />
              </div>
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
}