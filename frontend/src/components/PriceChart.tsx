import { useMemo } from "react";
import type { PricePoint } from "../types";
import { pct } from "./ui";

export function PriceChart({ data, height = 160 }: { data: PricePoint[]; height?: number }) {
  const shape = useMemo(() => {
    if (!data || data.length < 2) return null;
    const closes = data.map((d) => d.close);
    const min = Math.min(...closes);
    const max = Math.max(...closes);
    const width = 800;
    const pad = 8;
    const range = max - min || 1;
    const points = data.map((point, index) => {
      const x = pad + (index / (data.length - 1)) * (width - pad * 2);
      const y = pad + (1 - (point.close - min) / range) * (height - pad * 2);
      return [x, y] as const;
    });
    const line = points.map(([x, y], i) => `${i === 0 ? "M" : "L"}${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
    const area = `${line} L${width - pad},${height - pad} L${pad},${height - pad} Z`;
    const first = closes[0];
    const last = closes[closes.length - 1];
    return { line, area, first, last, min, max, change: last / first - 1 };
  }, [data, height]);

  if (!shape) {
    return <div className="flex h-40 items-center justify-center text-xs text-slate-600">No price history</div>;
  }
  const rising = shape.change >= 0;
  const stroke = rising ? "#34d399" : "#fb7185";
  return (
    <div>
      <div className="mb-1 flex items-end justify-between">
        <div className="font-mono text-2xl font-semibold text-slate-100">
          ${shape.last.toFixed(2)}
        </div>
        <div className={`font-mono text-xs ${rising ? "text-emerald-300" : "text-rose-300"}`}>
          {pct(shape.change, 1, true)} over period
        </div>
      </div>
      <svg viewBox={`0 0 800 ${height}`} className="h-40 w-full" preserveAspectRatio="none">
        <defs>
          <linearGradient id="priceFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={stroke} stopOpacity="0.25" />
            <stop offset="100%" stopColor={stroke} stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={shape.area} fill="url(#priceFill)" />
        <path d={shape.line} fill="none" stroke={stroke} strokeWidth="2" vectorEffect="non-scaling-stroke" />
      </svg>
      <div className="flex justify-between font-mono text-[10px] text-slate-600">
        <span>{data[0]?.date}</span>
        <span>low ${shape.min.toFixed(2)} · high ${shape.max.toFixed(2)}</span>
        <span>{data[data.length - 1]?.date}</span>
      </div>
    </div>
  );
}
