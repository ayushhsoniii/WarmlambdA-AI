import React, { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

/**
 * Minimal Plotly wrapper — transparent bg, Inter font,
 * soft grid lines, horizontal legend.
 */
export default function PlotlyChart({ data, layout = {}, config = {}, height = 340 }) {
  const ref = useRef(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const txt  = "#94a3b8";
    const grid = "rgba(255,255,255,0.04)";

    const axisDefaults = {
      gridcolor: grid,
      zerolinecolor: "rgba(255,255,255,0.08)",
      tickfont: { color: txt, size: 11 },
      titlefont: { color: "#cbd5e1", size: 12 },
    };

    const merged = {
      autosize: true,
      height,
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: "Inter, system-ui, sans-serif", size: 12, color: txt },
      margin: { l: 48, r: 16, t: 24, b: 40, ...(layout.margin || {}) },
      hovermode: layout.hovermode || "x unified",
      hoverlabel: {
        bgcolor: "#19191b",
        bordercolor: "#35353a",
        font: { color: "#e2e8f0", size: 12 },
      },
      legend: {
        orientation: "h", yanchor: "bottom", y: 1.02, xanchor: "left", x: 0,
        font: { color: "#94a3b8", size: 11 },
        ...(layout.legend || {}),
      },
      xaxis: { ...axisDefaults, ...(layout.xaxis || {}) },
      yaxis: { ...axisDefaults, ...(layout.yaxis || {}) },
      ...layout,
    };

    // Re-apply axis defaults after spread
    merged.xaxis = { ...axisDefaults, ...(layout.xaxis || {}) };
    merged.yaxis = { ...axisDefaults, ...(layout.yaxis || {}) };
    merged.margin = { l: 48, r: 16, t: 24, b: 40, ...(layout.margin || {}) };

    if (layout.yaxis2) {
      merged.yaxis2 = {
        gridcolor: "rgba(0,0,0,0)",
        zerolinecolor: "rgba(255,255,255,0.08)",
        tickfont: { color: txt, size: 11 },
        titlefont: { color: "#cbd5e1", size: 12 },
        ...layout.yaxis2,
      };
    }

    Plotly.react(el, data, merged, {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d"],
      ...config,
    });

    const ro = new ResizeObserver(() => {
      if (ref.current) Plotly.Plots.resize(ref.current);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [data, layout, config, height]);

  useEffect(() => () => { if (ref.current) Plotly.purge(ref.current); }, []);

  return <div ref={ref} className="w-full" style={{ minHeight: `${height}px` }} />;
}
