import React from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import { CssBaseline, ThemeProvider, createTheme } from "@mui/material";
import RiskHome from "./RiskHome";
import StudentDetail from "./StudentDetail";

const theme = createTheme({
  palette: {
    primary: {
      main: "#1E40AF",      // Professional deep blue
      light: "#3B82F6",
      dark: "#1E3A8A",
    },
    secondary: {
      main: "#64748B",      // Slate gray
      light: "#94A3B8",
      dark: "#334155",
    },
    success: {
      main: "#059669",      // Deep green for low risk
    },
    warning: {
      main: "#D97706",      // Amber for medium risk
    },
    error: {
      main: "#DC2626",      // Deep red for high risk
    },
    background: {
      default: "#F8FAFC",   // Very light blue-gray
      paper: "#FFFFFF",
    },
  },
  typography: {
    fontFamily: '"Inter", "Roboto", "Helvetica", "Arial", sans-serif',
    h1: { fontWeight: 800, color: "#0F172A", letterSpacing: "-0.5px" },
    h2: { fontWeight: 800, color: "#0F172A", letterSpacing: "-0.5px" },
    h3: { fontWeight: 800, color: "#1E293B" },
    h4: { fontWeight: 700, color: "#1E293B" },
    h5: { fontWeight: 700, color: "#334155" },
    h6: { fontWeight: 600, color: "#334155" },
    body1: { color: "#475569", lineHeight: 1.6 },
    body2: { color: "#64748B", lineHeight: 1.6 },
  },
  components: {
    MuiButton: {
      styleOverrides: {
        root: {
          textTransform: "none",
          fontWeight: 600,
          borderRadius: "6px",
          transition: "all 0.2s ease",
        },
        contained: {
          boxShadow: "0 1px 2px 0 rgba(15, 23, 42, 0.05)",
          "&:hover": {
            boxShadow: "0 4px 6px -1px rgba(15, 23, 42, 0.1)",
          },
        },
      },
    },
    MuiCard: {
      styleOverrides: {
        root: {
          borderRadius: "8px",
          border: "1px solid #E2E8F0",
          boxShadow: "0 1px 3px 0 rgba(15, 23, 42, 0.1)",
          "&:hover": {
            boxShadow: "0 4px 6px -1px rgba(15, 23, 42, 0.1)",
          },
        },
      },
    },
  },
});

export default function App() {
  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<RiskHome />} />
          <Route path="/student/:studentId" element={<StudentDetail />} />
        </Routes>
      </BrowserRouter>
    </ThemeProvider>
  );
}