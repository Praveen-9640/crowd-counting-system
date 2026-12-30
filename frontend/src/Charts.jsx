import React from "react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
const colors = ["#818cf8", "#43dfbc", "#ff974e"];
export const Chart = React.memo(function Chart({ title, rows, fields }) {
  return (
    <article>
      <h3>{title}</h3>
      <div className="flex gap-3">
        {fields.map((f, i) => (
          <small key={f} style={{ color: colors[i] }}>
            {f}
          </small>
        ))}
      </div>
      {rows.length ? (
        <ResponsiveContainer width="100%" height={165}>
          <AreaChart data={rows} margin={{ top: 15, right: 8 }}>
            <CartesianGrid vertical={false} stroke="#273249" />
            <XAxis dataKey="frame" tick={{ fontSize: 10 }} minTickGap={35} />
            <YAxis width={38} tick={{ fontSize: 10 }} />
            <Tooltip
              contentStyle={{
                background: "#101827",
                border: "1px solid #354158",
              }}
              labelFormatter={(n) => "Frame " + n}
            />
            {fields.map((f, i) => (
              <Area
                key={f}
                type="linear"
                dataKey={f}
                stroke={colors[i]}
                fill={colors[i]}
                fillOpacity={0.1}
                strokeWidth={2}
                isAnimationActive={false}
                dot={rows.length === 1}
              />
            ))}
          </AreaChart>
        </ResponsiveContainer>
      ) : (
        <div className="empty">Waiting for frames</div>
      )}
    </article>
  );
});
export const Density = React.memo(function Density({ values }) {
  return (
    <article>
      <h3>Density by grid cell</h3>
      <small>Number of cells per level</small>
      {values ? (
        ["Low", "Moderate", "High", "Critical"].map((name, i) => (
          <div key={name} className="flex items-center gap-2 mt-3">
            <span className="w-20">{name}</span>
            <div className="flex-1 bg-slate-800 rounded">
              <div
                className="h-2 rounded"
                style={{
                  background: ["#43dfbc", "#fed651", "#ff974e", "#ff5676"][i],
                  width:
                    (100 * values[i]) / values.reduce((a, b) => a + b) + "%",
                }}
              />
            </div>
            {values[i]}
          </div>
        ))
      ) : (
        <div className="empty">Waiting for frames</div>
      )}
    </article>
  );
});
