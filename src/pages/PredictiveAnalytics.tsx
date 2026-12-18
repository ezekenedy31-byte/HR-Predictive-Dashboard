import React, { useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Info,
  RotateCcw,
} from 'lucide-react';
import { PlotlyChart } from '../components/PlotlyChart';
import { formatCAD } from '../data/csvLoader';
import {
  compute3DSurfaceGrid,
  simulateWhatIf,
  summarizeForecasts,
} from '../ml/mlPipeline';
import type {
  HypotheticalProfile,
  MLBundle,
  ParsedDataset,
  WhatIfScenario,
} from '../types/workforce';

interface PredictiveAnalyticsProps {
  dataset: ParsedDataset;
  mlBundle: MLBundle;
  isDark: boolean;
}

const DEFAULT_SCENARIO: WhatIfScenario = {
  salaryIncreasePct: 0,
  overtimeReductionPct: 0,
  satisfactionDelta: 0,
  workloadReduction: 0,
  managerSupportDelta: 0,
};

export const PredictiveAnalytics: React.FC<PredictiveAnalyticsProps> = ({
  dataset,
  mlBundle,
  isDark,
}) => {
  const [surfaceMode, setSurfaceMode] = useState<'3d' | '2d'>('3d');
  const [surfacePreset, setSurfacePreset] = useState<'median' | 'field' | 'office'>(
    'median',
  );
  const [scenario, setScenario] = useState<WhatIfScenario>(DEFAULT_SCENARIO);
  const [perfExpanded, setPerfExpanded] = useState(false);

  const baseline90 = useMemo(
    () => summarizeForecasts(mlBundle.currentPredictions, 90, true),
    [mlBundle.currentPredictions],
  );
  const baseline60 = useMemo(
    () =>
      summarizeForecasts(
        mlBundle.currentPredictions,
        60,
        mlBundle.metrics60.supported,
        mlBundle.metrics60.unsupportedReason,
      ),
    [mlBundle.currentPredictions, mlBundle.metrics60],
  );
  const baseline30 = useMemo(
    () =>
      summarizeForecasts(
        mlBundle.currentPredictions,
        30,
        mlBundle.metrics30.supported,
        mlBundle.metrics30.unsupportedReason,
      ),
    [mlBundle.currentPredictions, mlBundle.metrics30],
  );

  const hasScenarioChanges =
    scenario.salaryIncreasePct !== 0 ||
    scenario.overtimeReductionPct !== 0 ||
    scenario.satisfactionDelta !== 0 ||
    scenario.workloadReduction !== 0 ||
    scenario.managerSupportDelta !== 0;

  const simulatedPredictions = useMemo(() => {
    if (!hasScenarioChanges) return mlBundle.currentPredictions;
    return simulateWhatIf(dataset.current, mlBundle, scenario);
  }, [hasScenarioChanges, dataset.current, mlBundle, scenario]);

  const sim90 = useMemo(
    () => summarizeForecasts(simulatedPredictions, 90, true),
    [simulatedPredictions],
  );
  const sim60 = useMemo(
    () =>
      summarizeForecasts(
        simulatedPredictions,
        60,
        mlBundle.metrics60.supported,
        mlBundle.metrics60.unsupportedReason,
      ),
    [simulatedPredictions, mlBundle.metrics60],
  );
  const sim30 = useMemo(
    () =>
      summarizeForecasts(
        simulatedPredictions,
        30,
        mlBundle.metrics30.supported,
        mlBundle.metrics30.unsupportedReason,
      ),
    [simulatedPredictions, mlBundle.metrics30],
  );

  // Departmental Baseline vs Simulated Forecasts
  const deptForecasts = useMemo(() => {
    const depts = Array.from(
      new Set(mlBundle.currentPredictions.map((p) => p.employee.Department)),
    ).sort();

    return depts
      .map((dept) => {
        const baseItems = mlBundle.currentPredictions.filter(
          (p) => p.employee.Department === dept,
        );
        const simItems = simulatedPredictions.filter(
          (p) => p.employee.Department === dept,
        );
        const baseDep = baseItems.reduce((acc, p) => acc + p.prob90, 0);
        const simDep = simItems.reduce((acc, p) => acc + p.prob90, 0);
        const baseCost = baseItems.reduce(
          (acc, p) => acc + p.prob90 * p.replacementCostCAD,
          0,
        );
        const simCost = simItems.reduce(
          (acc, p) => acc + p.prob90 * p.replacementCostCAD,
          0,
        );
        return {
          department: dept,
          headcount: baseItems.length,
          baseDep,
          simDep,
          baseRatePct: baseItems.length > 0 ? (baseDep / baseItems.length) * 100 : 0,
          baseCost,
          simCost,
        };
      })
      .sort((a, b) => b.baseDep - a.baseDep);
  }, [mlBundle.currentPredictions, simulatedPredictions]);

  // Top Drivers (numerical + key categoricals)
  const topDrivers = useMemo(
    () => mlBundle.topDrivers90.slice(0, 12).reverse(),
    [mlBundle.topDrivers90],
  );

  // 3D Surface Grid via actual TensorFlow.js logistic regression inference
  const surfaceBaseProfile = useMemo<HypotheticalProfile>(() => {
    const base = mlBundle.representativeProfile;
    if (surfacePreset === 'field') {
      return {
        ...base,
        Department: 'Maintenance',
        Job_Role: 'Maintenance Technician',
        Work_Location: 'Fort McMurray',
        Work_Arrangement: 'Field',
        Shift_Pattern: 'Night',
        Workload_Score: 4,
      };
    }
    if (surfacePreset === 'office') {
      return {
        ...base,
        Department: 'Engineering',
        Job_Role: 'Project Engineer',
        Work_Location: 'Calgary',
        Work_Arrangement: 'Office',
        Shift_Pattern: 'Day',
        Workload_Score: 3,
      };
    }
    return base;
  }, [mlBundle.representativeProfile, surfacePreset]);

  const surfaceData = useMemo(() => {
    const xOvertime = Array.from({ length: 19 }, (_, i) => i * 2); // 0 to 36 hrs
    const ySatisfaction = Array.from({ length: 17 }, (_, i) =>
      Number((1 + i * 0.25).toFixed(2)),
    ); // 1.0 to 5.0
    const zGrid = compute3DSurfaceGrid(
      surfaceBaseProfile,
      mlBundle,
      xOvertime,
      ySatisfaction,
    );
    return { xOvertime, ySatisfaction, zGrid };
  }, [surfaceBaseProfile, mlBundle]);

  const horizonCards = [baseline30, baseline60, baseline90];
  const allMetrics = [
    mlBundle.metrics30,
    mlBundle.metrics60,
    mlBundle.model90.metrics,
  ];

  return (
    <div className="space-y-6">
      {/* Horizon Forecast Strip (30 / 60 / 90 Days) */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {horizonCards.map((fc) => (
          <div
            key={fc.horizonDays}
            className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5"
          >
            <div className="flex items-baseline justify-between gap-2">
              <p className="text-xs font-semibold text-neutral-500 dark:text-neutral-400">
                {fc.horizonDays}-Day Departure Forecast
              </p>
              <span className="text-xs font-mono tabular-nums text-neutral-400">
                {fc.supported ? `${(fc.workforceRate * 100).toFixed(1)}% of active` : 'Unavailable'}
              </span>
            </div>

            {fc.supported ? (
              <>
                <div className="mt-2 flex items-baseline gap-2.5">
                  <span className="text-3xl font-bold font-display tabular-nums text-[#FF6B00]">
                    {fc.expectedDepartures.toFixed(1)}
                  </span>
                  <span className="text-xs text-neutral-500 dark:text-neutral-400 tabular-nums">
                    expected exits (95% CI: {fc.ciLow.toFixed(1)}–{fc.ciHigh.toFixed(1)})
                  </span>
                </div>
                <div className="mt-3 pt-3 border-t border-neutral-100 dark:border-neutral-800 flex items-baseline justify-between text-xs">
                  <span className="text-neutral-500 dark:text-neutral-400">
                    Financial Exposure
                  </span>
                  <span className="font-mono tabular-nums font-semibold text-neutral-900 dark:text-neutral-100">
                    {formatCAD(fc.expectedCostCAD)}
                  </span>
                </div>
                <p className="mt-1 text-[11px] text-neutral-400 tabular-nums text-right">
                  95% CI: {formatCAD(fc.costCiLow)} – {formatCAD(fc.costCiHigh)}
                </p>
              </>
            ) : (
              <p className="mt-3 text-xs text-amber-700 dark:text-amber-300">
                {fc.unsupportedReason}
              </p>
            )}
          </div>
        ))}
      </section>

      {/* Departmental Forecast & Key Model Drivers */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-3">
            <h2 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Forecasted 90-Day Departmental Attrition &amp; Financial Exposure
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Summed predicted probabilities across {dataset.current.length} active employees
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
                  <th className="py-2.5 pr-3 font-medium">Department</th>
                  <th className="py-2.5 px-2 font-medium text-right">Active</th>
                  <th className="py-2.5 px-2 font-medium text-right">Expected Exits</th>
                  <th className="py-2.5 px-2 font-medium text-right">Forecast Rate</th>
                  <th className="py-2.5 pl-2 font-medium text-right">Exposure (CAD)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800">
                {deptForecasts.map((d) => (
                  <tr
                    key={d.department}
                    className="hover:bg-neutral-50 dark:hover:bg-neutral-900/50 transition-colors"
                  >
                    <td className="py-2.5 pr-3 font-medium text-neutral-900 dark:text-neutral-100">
                      {d.department}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums text-neutral-600 dark:text-neutral-300">
                      {d.headcount}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums font-semibold text-[#FF6B00]">
                      {d.baseDep.toFixed(1)}
                    </td>
                    <td className="py-2.5 px-2 text-right font-mono tabular-nums text-neutral-700 dark:text-neutral-300">
                      {d.baseRatePct.toFixed(1)}%
                    </td>
                    <td className="py-2.5 pl-2 text-right font-mono tabular-nums font-medium text-neutral-900 dark:text-neutral-100">
                      {formatCAD(d.baseCost)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h2 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Key Factors Associated with 90-Day Attrition
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Standardized log-odds coefficients from trained TensorFlow.js Logistic Regression
            </p>
          </div>
          <PlotlyChart
            isDark={isDark}
            height={320}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                y: topDrivers.map((d) => d.label),
                x: topDrivers.map((d) => Number(d.weight.toFixed(3))),
                marker: {
                  color: topDrivers.map((d) =>
                    d.weight >= 0 ? '#FF6B00' : '#10B981',
                  ),
                },
                hovertemplate:
                  '%{y}<br>Log-Odds Weight: %{x:+.3f}<extra></extra>',
              },
            ]}
            layout={{
              margin: { t: 12, r: 20, b: 40, l: 155 },
              xaxis: {
                title: { text: 'Log-Odds Coefficient (Protective ← 0 → Risk)' },
                zeroline: true,
              },
              yaxis: { automargin: true },
            }}
          />
        </div>
      </section>

      {/* Interactive 3D Attrition Probability Surface (+ 2D Alternative) */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-neutral-100 dark:border-neutral-800 pb-4 mb-4">
          <div>
            <h2 className="text-base font-semibold font-display text-neutral-900 dark:text-white">
              Attrition Probability Surface (Overtime × Job Satisfaction)
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Real-time model inference across 323 hypothetical grid points · Drag to rotate, scroll to zoom
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <select
              aria-label="Representative baseline profile"
              value={surfacePreset}
              onChange={(e) =>
                setSurfacePreset(e.target.value as 'median' | 'field' | 'office')
              }
              className="rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-1.5 text-xs font-medium text-neutral-800 dark:text-neutral-200 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="median">Representative: Company Median Profile</option>
              <option value="field">Representative: Fort McMurray Field Tech</option>
              <option value="office">Representative: Calgary Office Engineer</option>
            </select>

            <div className="inline-flex items-center p-1 rounded-lg bg-neutral-100 dark:bg-neutral-800">
              <button
                type="button"
                onClick={() => setSurfaceMode('3d')}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  surfaceMode === '3d'
                    ? 'bg-white dark:bg-[#171717] text-neutral-900 dark:text-white shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-white'
                }`}
              >
                3D Surface
              </button>
              <button
                type="button"
                onClick={() => setSurfaceMode('2d')}
                className={`px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  surfaceMode === '2d'
                    ? 'bg-white dark:bg-[#171717] text-neutral-900 dark:text-white shadow-xs'
                    : 'text-neutral-600 dark:text-neutral-400 hover:text-neutral-900 dark:hover:text-white'
                }`}
              >
                2D Contour View
              </button>
            </div>
          </div>
        </div>

        <div className="text-xs text-neutral-500 dark:text-neutral-400 mb-3">
          Fixed profile baseline: {surfaceBaseProfile.Job_Role} ({surfaceBaseProfile.Department}) ·{' '}
          {surfaceBaseProfile.Work_Location} · {surfaceBaseProfile.Shift_Pattern} shift · Salary{' '}
          <span className="font-mono tabular-nums">{formatCAD(surfaceBaseProfile.Annual_Salary_CAD)}</span> ·
          Workload {surfaceBaseProfile.Workload_Score}/5
        </div>

        {surfaceMode === '3d' ? (
          <PlotlyChart
            isDark={isDark}
            height={470}
            data={[
              {
                type: 'surface',
                x: surfaceData.xOvertime,
                y: surfaceData.ySatisfaction,
                z: surfaceData.zGrid,
                colorscale: [
                  [0, '#10B981'],
                  [0.35, '#EAB308'],
                  [0.68, '#FF6B00'],
                  [1, '#DC2626'],
                ],
                cmin: 0,
                cmax: 80,
                colorbar: {
                  title: { text: '90d Risk (%)' },
                  thickness: 14,
                },
                hovertemplate:
                  'Overtime: %{x} hrs/mo<br>Job Satisfaction: %{y:.2f}/5<br>Est. 90d Attrition: %{z:.1f}%<extra></extra>',
              } as Plotly.Data,
            ]}
            layout={{
              margin: { t: 10, r: 10, b: 10, l: 10 },
              scene: {
                xaxis: {
                  title: { text: 'Monthly Overtime (Hrs)' },
                  gridcolor: isDark ? '#333' : '#ddd',
                },
                yaxis: {
                  title: { text: 'Job Satisfaction (1–5)' },
                  gridcolor: isDark ? '#333' : '#ddd',
                },
                zaxis: {
                  title: { text: '90d Attrition Prob (%)' },
                  range: [0, 85],
                  gridcolor: isDark ? '#333' : '#ddd',
                },
                camera: {
                  eye: { x: 1.55, y: -1.65, z: 1.15 },
                },
              },
            }}
          />
        ) : (
          <PlotlyChart
            isDark={isDark}
            height={430}
            data={[
              {
                type: 'contour',
                x: surfaceData.xOvertime,
                y: surfaceData.ySatisfaction,
                z: surfaceData.zGrid,
                colorscale: [
                  [0, '#10B981'],
                  [0.35, '#EAB308'],
                  [0.68, '#FF6B00'],
                  [1, '#DC2626'],
                ],
                zmin: 0,
                zmax: 80,
                contours: {
                  coloring: 'heatmap',
                  showlabels: true,
                  labelfont: { size: 11, color: '#FFFFFF' },
                },
                colorbar: { title: { text: '90d Risk (%)' }, thickness: 14 },
                hovertemplate:
                  'Overtime: %{x} hrs/mo<br>Job Satisfaction: %{y:.2f}/5<br>Est. 90d Attrition: %{z:.1f}%<extra></extra>',
              } as Plotly.Data,
            ]}
            layout={{
              margin: { t: 20, r: 20, b: 50, l: 64 },
              xaxis: { title: { text: 'Monthly Overtime (Hours in Last 30 Days)' } },
              yaxis: { title: { text: 'Job Satisfaction Score (1.0 – 5.0)' } },
            }}
          />
        )}
      </section>

      {/* What-If Retention Scenario Analysis */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-neutral-100 dark:border-neutral-800 pb-4 mb-5">
          <div>
            <h2 className="text-base font-semibold font-display text-neutral-900 dark:text-white">
              What-If Retention Scenario Analysis
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Adjust workplace levers across active employees to simulate model-estimated attrition and replacement cost shifts
            </p>
          </div>
          {hasScenarioChanges && (
            <button
              type="button"
              onClick={() => setScenario(DEFAULT_SCENARIO)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 px-3.5 py-1.5 text-xs font-medium text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Scenario
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Sliders */}
          <div className="lg:col-span-5 space-y-4">
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="wi-salary" className="font-medium text-neutral-700 dark:text-neutral-300">
                  Salary Increase
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#FF6B00]">
                  +{scenario.salaryIncreasePct}%
                </span>
              </div>
              <input
                id="wi-salary"
                type="range"
                min={0}
                max={25}
                step={1}
                value={scenario.salaryIncreasePct}
                onChange={(e) =>
                  setScenario((s) => ({ ...s, salaryIncreasePct: Number(e.target.value) }))
                }
                className="w-full forge-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="wi-overtime" className="font-medium text-neutral-700 dark:text-neutral-300">
                  Monthly Overtime Reduction
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#FF6B00]">
                  -{scenario.overtimeReductionPct}%
                </span>
              </div>
              <input
                id="wi-overtime"
                type="range"
                min={0}
                max={60}
                step={5}
                value={scenario.overtimeReductionPct}
                onChange={(e) =>
                  setScenario((s) => ({ ...s, overtimeReductionPct: Number(e.target.value) }))
                }
                className="w-full forge-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="wi-sat" className="font-medium text-neutral-700 dark:text-neutral-300">
                  Job Satisfaction Improvement
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#FF6B00]">
                  +{scenario.satisfactionDelta.toFixed(1)} pts
                </span>
              </div>
              <input
                id="wi-sat"
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={scenario.satisfactionDelta}
                onChange={(e) =>
                  setScenario((s) => ({ ...s, satisfactionDelta: Number(e.target.value) }))
                }
                className="w-full forge-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="wi-work" className="font-medium text-neutral-700 dark:text-neutral-300">
                  Workload Score Reduction
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#FF6B00]">
                  -{scenario.workloadReduction.toFixed(1)} pts
                </span>
              </div>
              <input
                id="wi-work"
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={scenario.workloadReduction}
                onChange={(e) =>
                  setScenario((s) => ({ ...s, workloadReduction: Number(e.target.value) }))
                }
                className="w-full forge-slider"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <label htmlFor="wi-mgr" className="font-medium text-neutral-700 dark:text-neutral-300">
                  Manager Support Improvement
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#FF6B00]">
                  +{scenario.managerSupportDelta.toFixed(1)} pts
                </span>
              </div>
              <input
                id="wi-mgr"
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={scenario.managerSupportDelta}
                onChange={(e) =>
                  setScenario((s) => ({ ...s, managerSupportDelta: Number(e.target.value) }))
                }
                className="w-full forge-slider"
              />
            </div>

            <div className="rounded-lg border border-neutral-200 dark:border-neutral-800 bg-neutral-50 dark:bg-neutral-900/60 p-3 text-xs text-neutral-600 dark:text-neutral-400 flex items-start gap-2">
              <Info className="w-4 h-4 shrink-0 mt-0.5 text-[#FF6B00]" />
              <span>
                Model-based scenario estimate — reflects learned statistical associations in historical data, not guaranteed causal outcomes.
              </span>
            </div>
          </div>

          {/* Scenario Comparison */}
          <div className="lg:col-span-7 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              {[
                { label: '30-Day Horizon', base: baseline30, sim: sim30 },
                { label: '60-Day Horizon', base: baseline60, sim: sim60 },
                { label: '90-Day Horizon', base: baseline90, sim: sim90 },
              ].map((item) => {
                const depDiff = item.sim.expectedDepartures - item.base.expectedDepartures;
                const costDiff = item.sim.expectedCostCAD - item.base.expectedCostCAD;
                return (
                  <div
                    key={item.label}
                    className="rounded-lg border border-neutral-200 dark:border-neutral-800 p-4"
                  >
                    <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
                      {item.label}
                    </p>
                    {item.base.supported ? (
                      <>
                        <div className="mt-2 flex items-baseline justify-between">
                          <span className="text-xs text-neutral-500">Baseline</span>
                          <span className="font-mono tabular-nums text-sm font-semibold text-neutral-900 dark:text-white">
                            {item.base.expectedDepartures.toFixed(1)} exits
                          </span>
                        </div>
                        <div className="mt-1 flex items-baseline justify-between">
                          <span className="text-xs text-neutral-500">Simulated</span>
                          <span className="font-mono tabular-nums text-sm font-semibold text-[#FF6B00]">
                            {item.sim.expectedDepartures.toFixed(1)} exits
                          </span>
                        </div>
                        <div className="mt-2 pt-2 border-t border-neutral-100 dark:border-neutral-800 text-xs font-mono tabular-nums">
                          <div
                            className={
                              depDiff <= -0.05
                                ? 'text-emerald-600 dark:text-emerald-400 font-semibold'
                                : depDiff >= 0.05
                                  ? 'text-red-600 dark:text-red-400 font-semibold'
                                  : 'text-neutral-500'
                            }
                          >
                            {depDiff > 0 ? `+${depDiff.toFixed(1)}` : depDiff.toFixed(1)} departures
                          </div>
                          <div className="text-neutral-500 dark:text-neutral-400 mt-0.5">
                            {costDiff > 0 ? `+${formatCAD(costDiff)}` : formatCAD(costDiff)} exposure
                          </div>
                        </div>
                      </>
                    ) : (
                      <p className="mt-2 text-xs text-neutral-400">Unsupported horizon</p>
                    )}
                  </div>
                );
              })}
            </div>

            <PlotlyChart
              isDark={isDark}
              height={265}
              data={[
                {
                  type: 'bar',
                  name: 'Baseline Expected (90d)',
                  x: deptForecasts.map((d) => d.department),
                  y: deptForecasts.map((d) => Number(d.baseDep.toFixed(2))),
                  marker: { color: isDark ? '#52525B' : '#A1A1AA' },
                },
                {
                  type: 'bar',
                  name: 'Simulated Scenario (90d)',
                  x: deptForecasts.map((d) => d.department),
                  y: deptForecasts.map((d) => Number(d.simDep.toFixed(2))),
                  marker: { color: '#FF6B00' },
                },
              ]}
              layout={{
                barmode: 'group',
                margin: { t: 24, r: 16, b: 68, l: 44 },
                legend: { orientation: 'h', y: 1.15, x: 0 },
                xaxis: { tickangle: -20 },
                yaxis: { title: { text: 'Expected 90d Exits' }, rangemode: 'tozero' },
              }}
            />
          </div>
        </div>
      </section>

      {/* Collapsible Model Performance & Methodology */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717]">
        <button
          type="button"
          onClick={() => setPerfExpanded((v) => !v)}
          className="w-full flex items-center justify-between gap-4 px-6 py-4 text-left cursor-pointer hover:bg-neutral-50 dark:hover:bg-neutral-900/40 rounded-xl transition-colors"
        >
          <div>
            <h2 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Model Performance, Chronological Validation &amp; Methodology
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Out-of-time test evaluation (90d ROC-AUC: {mlBundle.model90.metrics.rocAuc.toFixed(3)}) · Click to{' '}
              {perfExpanded ? 'collapse' : 'inspect'}
            </p>
          </div>
          {perfExpanded ? (
            <ChevronUp className="w-4 h-4 text-neutral-500 shrink-0" />
          ) : (
            <ChevronDown className="w-4 h-4 text-neutral-500 shrink-0" />
          )}
        </button>

        {perfExpanded && (
          <div className="px-6 pb-6 pt-2 border-t border-neutral-100 dark:border-neutral-800 space-y-4">
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
                    <th className="py-2 pr-3 font-medium">Horizon Model</th>
                    <th className="py-2 px-2 font-medium text-right">Eligible n</th>
                    <th className="py-2 px-2 font-medium text-right">Base Rate</th>
                    <th className="py-2 px-2 font-medium text-right">Accuracy</th>
                    <th className="py-2 px-2 font-medium text-right">Precision</th>
                    <th className="py-2 px-2 font-medium text-right">Recall</th>
                    <th className="py-2 px-2 font-medium text-right">F1 Score</th>
                    <th className="py-2 pl-2 font-medium text-right">ROC-AUC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800">
                  {allMetrics.map((m) => (
                    <tr key={m.horizonDays}>
                      <td className="py-2.5 pr-3 font-medium text-neutral-900 dark:text-neutral-100">
                        {m.horizonDays}-Day Logistic Regression
                        <div className="text-[11px] font-normal text-neutral-500">
                          Train: {m.trainDateRange} ({m.trainCount}) · Test: {m.testDateRange} ({m.testCount})
                        </div>
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {m.eligibleTotal}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {(m.baseRate * 100).toFixed(1)}%
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {m.supported ? `${(m.accuracy * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {m.supported ? `${(m.precision * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {m.supported ? `${(m.recall * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-2.5 px-2 text-right font-mono tabular-nums">
                        {m.supported ? m.f1.toFixed(3) : '—'}
                      </td>
                      <td className="py-2.5 pl-2 text-right font-mono tabular-nums font-semibold text-[#FF6B00]">
                        {m.supported ? m.rocAuc.toFixed(3) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs text-neutral-600 dark:text-neutral-400">
              <div>
                <p className="font-semibold text-neutral-800 dark:text-neutral-200 mb-1">
                  Pipeline &amp; Leakage Controls
                </p>
                <p>
                  Models are trained in TensorFlow.js using L2-regularized binary cross-entropy logistic regression on a strict 80% / 20% chronological split. Median imputation, categorical one-hot encoding, and z-score standardization are fit exclusively on the training partition. Identifiers, dates, exit statuses, outcome fields, replacement cost, and protected attributes are excluded.
                </p>
              </div>
              <div>
                <p className="font-semibold text-neutral-800 dark:text-neutral-200 mb-1">
                  Model Limitations
                </p>
                <p>
                  Dataset records are synthetic and reflect point-in-time cohorts rather than longitudinal employee panels. Estimated departure counts represent calibrated expected-value sums with Poisson-binomial uncertainty bounds and assume future operational conditions resemble the historical training horizon.
                </p>
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
