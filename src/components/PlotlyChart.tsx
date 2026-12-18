import React, { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout: Partial<Plotly.Layout>;
  config?: Partial<Plotly.Config>;
  className?: string;
  height?: number;
  isDark?: boolean;
}

type PlotlyHTMLElement = HTMLDivElement & {
  _fullLayout?: unknown;
};

export const PlotlyChart: React.FC<PlotlyChartProps> = ({
  data,
  layout,
  config,
  className = '',
  height = 320,
  isDark = false,
}) => {
  const containerRef = useRef<PlotlyHTMLElement | null>(null);
  const plottedRef = useRef(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    let cancelled = false;

    const textColor = isDark ? '#E4E4E7' : '#171717';
    const mutedColor = isDark ? '#A1A1AA' : '#52525B';
    const gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(23,23,23,0.08)';

    const is3DScene = Boolean(layout.scene);

    const mergedLayout: Partial<Plotly.Layout> = {
      autosize: true,
      height,
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      font: {
        family: 'DM Sans, -apple-system, sans-serif',
        color: textColor,
        size: 12,
      },
      hoverlabel: {
        bgcolor: isDark ? '#18181B' : '#171717',
        bordercolor: '#FF6B00',
        font: {
          color: '#FFFFFF',
          family: 'DM Sans, sans-serif',
          size: 12,
        },
      },
      margin: { t: 24, r: 20, b: 44, l: 52 },
      ...layout,
    };

    if (!is3DScene) {
      mergedLayout.xaxis = {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        tickfont: { color: mutedColor, size: 11 },
        ...(layout.xaxis ?? {}),
      };
      mergedLayout.yaxis = {
        gridcolor: gridColor,
        zerolinecolor: gridColor,
        tickfont: { color: mutedColor, size: 11 },
        ...(layout.yaxis ?? {}),
      };
      if (layout.yaxis2) {
        mergedLayout.yaxis2 = {
          gridcolor: gridColor,
          zerolinecolor: gridColor,
          tickfont: { color: mutedColor, size: 11 },
          ...layout.yaxis2,
        };
      }
    } else {
      delete mergedLayout.xaxis;
      delete mergedLayout.yaxis;
    }

    const mergedConfig: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: [
        'select2d',
        'lasso2d',
        'autoScale2d',
        'hoverClosestCartesian',
        'hoverCompareCartesian',
        'toggleSpikelines',
      ],
      ...config,
    };

    Plotly.react(el, data, mergedLayout, mergedConfig)
      .then(() => {
        if (!cancelled) {
          plottedRef.current = true;
        }
      })
      .catch((err) => {
        console.error('Plotly render error:', err);
      });

    return () => {
      cancelled = true;
    };
  }, [data, layout, config, height, isDark]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const observer = new ResizeObserver(() => {
      if (
        plottedRef.current &&
        el &&
        el.offsetParent !== null &&
        el._fullLayout
      ) {
        try {
          void Plotly.Plots.resize(el);
        } catch {
          // Ignore resize errors if element is mid-transition
        }
      }
    });
    observer.observe(el);

    return () => {
      observer.disconnect();
      plottedRef.current = false;
      try {
        Plotly.purge(el);
      } catch {
        // Ignore purge errors on unmounted elements
      }
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className={`w-full ${className}`}
      style={{ minHeight: `${height}px` }}
    />
  );
};
