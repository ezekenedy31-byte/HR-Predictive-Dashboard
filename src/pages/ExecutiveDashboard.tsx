import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  RefreshCw,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import { PlotlyChart } from '../components/PlotlyChart';
import {
  applyDashboardFilters,
  formatCAD,
  isEligible90,
  mean,
  pearsonCorrelation,
} from '../data/csvLoader';
import { summarizeForecasts } from '../ml/mlPipeline';
import type {
  DashboardFilters,
  ExecutiveAISummary,
  MLBundle,
  ParsedDataset,
} from '../types/workforce';

interface ExecutiveDashboardProps {
  dataset: ParsedDataset;
  mlBundle: MLBundle;
  isDark: boolean;
}

export const ExecutiveDashboard: React.FC<ExecutiveDashboardProps> = ({
  dataset,
  mlBundle,
  isDark,
}) => {
  const [filters, setFilters] = useState<DashboardFilters>({
    department: 'All',
    jobRole: 'All',
    workLocation: 'All',
    shiftPattern: 'All',
  });

  const [aiSummary, setAiSummary] = useState<ExecutiveAISummary | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  const hasActiveFilter =
    filters.department !== 'All' ||
    filters.jobRole !== 'All' ||
    filters.workLocation !== 'All' ||
    filters.shiftPattern !== 'All';

  const filteredCurrent = useMemo(
    () => applyDashboardFilters(dataset.current, filters),
    [dataset.current, filters],
  );

  const filteredRecentExits = useMemo(
    () => applyDashboardFilters(dataset.recentExits, filters),
    [dataset.recentExits, filters],
  );

  const filteredHistoricalEligible = useMemo(
    () => applyDashboardFilters(dataset.historical, filters).filter(isEligible90),
    [dataset.historical, filters],
  );

  const filteredPredictions = useMemo(() => {
    const allowedIds = new Set(filteredCurrent.map((c) => c.Employee_ID));
    return mlBundle.currentPredictions.filter((p) =>
      allowedIds.has(p.employee.Employee_ID),
    );
  }, [filteredCurrent, mlBundle.currentPredictions]);

  const forecast90 = useMemo(
    () => summarizeForecasts(filteredPredictions, 90, true),
    [filteredPredictions],
  );

  const kpis = useMemo(() => {
    const activeCount = filteredCurrent.length;
    const recentExitCount = filteredRecentExits.length;

    const histTotal = filteredHistoricalEligible.length;
    const histExits = filteredHistoricalEligible.filter(
      (r) => r.Attrition_Within_90_Days === 1,
    ).length;
    const histRate = histTotal > 0 ? histExits / histTotal : 0;

    const avgSat = mean(filteredCurrent.map((r) => r.Job_Satisfaction_Score));
    const avgOvertime = mean(
      filteredCurrent.map((r) => r.Overtime_Hours_Last_30_Days),
    );

    return {
      activeCount,
      recentExitCount,
      histTotal,
      histExits,
      histRate,
      avgSat,
      avgOvertime,
      expectedDepartures90: forecast90.expectedDepartures,
      ciLow: forecast90.ciLow,
      ciHigh: forecast90.ciHigh,
      expectedCost90: forecast90.expectedCostCAD,
      costCiLow: forecast90.costCiLow,
      costCiHigh: forecast90.costCiHigh,
    };
  }, [
    filteredCurrent,
    filteredRecentExits,
    filteredHistoricalEligible,
    forecast90,
  ]);

  // 1. Historical Attrition Trends by Snapshot Date
  const trendData = useMemo(() => {
    const byDate = new Map<string, { total: number; exits: number }>();
    for (const r of filteredHistoricalEligible) {
      const entry = byDate.get(r.Snapshot_Date) ?? { total: 0, exits: 0 };
      entry.total++;
      if (r.Attrition_Within_90_Days === 1) entry.exits++;
      byDate.set(r.Snapshot_Date, entry);
    }
    const dates = Array.from(byDate.keys()).sort();
    const rates = dates.map((d) => {
      const v = byDate.get(d)!;
      return v.total > 0 ? Number(((v.exits / v.total) * 100).toFixed(1)) : 0;
    });
    const counts = dates.map((d) => byDate.get(d)!.total);
    const exits = dates.map((d) => byDate.get(d)!.exits);
    return { dates, rates, counts, exits };
  }, [filteredHistoricalEligible]);

  // 2. Attrition Rate by Department
  const deptAttrition = useMemo(() => {
    const byDept = new Map<string, { total: number; exits: number }>();
    for (const r of filteredHistoricalEligible) {
      const entry = byDept.get(r.Department) ?? { total: 0, exits: 0 };
      entry.total++;
      if (r.Attrition_Within_90_Days === 1) entry.exits++;
      byDept.set(r.Department, entry);
    }
    return Array.from(byDept.entries())
      .map(([dept, v]) => ({
        dept,
        rate: v.total > 0 ? Number(((v.exits / v.total) * 100).toFixed(1)) : 0,
        total: v.total,
        exits: v.exits,
      }))
      .sort((a, b) => a.rate - b.rate);
  }, [filteredHistoricalEligible]);

  // 3. Job Satisfaction vs Historical Attrition
  const satisfactionData = useMemo(() => {
    const scores = [1, 2, 3, 4, 5];
    return scores.map((score) => {
      const subset = filteredHistoricalEligible.filter(
        (r) => Math.round(r.Job_Satisfaction_Score ?? 0) === score,
      );
      const exits = subset.filter((r) => r.Attrition_Within_90_Days === 1).length;
      const rate = subset.length > 0 ? Number(((exits / subset.length) * 100).toFixed(1)) : 0;
      return { score, total: subset.length, exits, rate };
    });
  }, [filteredHistoricalEligible]);

  // 4. Overtime x Workload Matrix
  const overtimeWorkload = useMemo(() => {
    const otBrackets = [
      { label: '0–7 hrs', min: 0, max: 7 },
      { label: '8–15 hrs', min: 8, max: 15 },
      { label: '16–22 hrs', min: 16, max: 22 },
      { label: '23+ hrs', min: 23, max: 999 },
    ];
    const workloads = [1, 2, 3, 4, 5];
    const z: Array<Array<number | null>> = [];
    const text: Array<Array<string>> = [];

    for (const w of workloads) {
      const rowZ: Array<number | null> = [];
      const rowText: string[] = [];
      for (const b of otBrackets) {
        const subset = filteredHistoricalEligible.filter((r) => {
          const ot = r.Overtime_Hours_Last_30_Days;
          const wl = r.Workload_Score;
          return (
            ot !== null &&
            wl !== null &&
            Math.round(wl) === w &&
            ot >= b.min &&
            ot <= b.max
          );
        });
        if (subset.length === 0) {
          rowZ.push(null);
          rowText.push('No records');
        } else {
          const exits = subset.filter((r) => r.Attrition_Within_90_Days === 1).length;
          const rate = Number(((exits / subset.length) * 100).toFixed(1));
          rowZ.push(rate);
          rowText.push(`${rate}% (${exits}/${subset.length})`);
        }
      }
      z.push(rowZ);
      text.push(rowText);
    }

    return {
      xLabels: otBrackets.map((b) => b.label),
      yLabels: workloads.map((w) => `Workload ${w}`),
      z,
      text,
    };
  }, [filteredHistoricalEligible]);

  // 5. Retention Factors: Resigned vs Retained Comparison
  const retentionFactors = useMemo(() => {
    const resigned = filteredHistoricalEligible.filter(
      (r) => r.Attrition_Within_90_Days === 1,
    );
    const retained = filteredHistoricalEligible.filter(
      (r) => r.Attrition_Within_90_Days === 0,
    );

    const metrics = [
      {
        label: 'Job Satisfaction (1–5)',
        key: 'Job_Satisfaction_Score' as const,
        scaleMax: 5,
      },
      {
        label: 'Manager Support (1–5)',
        key: 'Manager_Support_Score' as const,
        scaleMax: 5,
      },
      {
        label: 'Work-Life Balance (1–5)',
        key: 'Work_Life_Balance_Score' as const,
        scaleMax: 5,
      },
      {
        label: 'Engagement (0–100)',
        key: 'Engagement_Score' as const,
        scaleMax: 100,
      },
      {
        label: 'Training Hrs (90d)',
        key: 'Training_Hours_Last_90_Days' as const,
        scaleMax: 60,
      },
      {
        label: 'Monthly Overtime (Hrs)',
        key: 'Overtime_Hours_Last_30_Days' as const,
        scaleMax: 30,
      },
      {
        label: 'Workload Score (1–5)',
        key: 'Workload_Score' as const,
        scaleMax: 5,
      },
      {
        label: 'Months Since Promo',
        key: 'Months_Since_Last_Promotion' as const,
        scaleMax: 72,
      },
    ];

    return metrics.map((m) => {
      const retAvg = mean(retained.map((r) => r[m.key]));
      const resAvg = mean(resigned.map((r) => r[m.key]));
      return {
        label: m.label,
        retainedPctScale: Number(((retAvg / m.scaleMax) * 100).toFixed(1)),
        resignedPctScale: Number(((resAvg / m.scaleMax) * 100).toFixed(1)),
        retainedRaw: Number(retAvg.toFixed(2)),
        resignedRaw: Number(resAvg.toFixed(2)),
      };
    });
  }, [filteredHistoricalEligible]);

  // 6. Current Workforce Distribution by Department & Location
  const deptDistribution = useMemo(() => {
    const depts = Array.from(new Set(filteredCurrent.map((r) => r.Department))).sort();
    const locs = Array.from(new Set(dataset.current.map((r) => r.Work_Location))).sort();
    return {
      depts,
      series: locs.map((loc) => ({
        location: loc,
        counts: depts.map(
          (d) =>
            filteredCurrent.filter(
              (r) => r.Department === d && r.Work_Location === loc,
            ).length,
        ),
      })),
    };
  }, [filteredCurrent, dataset.current]);

  // 7. Correlation Heatmap
  const correlationMatrix = useMemo(() => {
    const vars = [
      { key: 'Attrition_Within_90_Days' as const, label: '90d Attrition' },
      { key: 'Job_Satisfaction_Score' as const, label: 'Job Satisfaction' },
      { key: 'Overtime_Hours_Last_30_Days' as const, label: 'Overtime (30d)' },
      { key: 'Engagement_Score' as const, label: 'Engagement' },
      { key: 'Workload_Score' as const, label: 'Workload' },
      { key: 'Months_Since_Last_Promotion' as const, label: 'Since Promo' },
      { key: 'Manager_Support_Score' as const, label: 'Mgr Support' },
      { key: 'Work_Life_Balance_Score' as const, label: 'Work-Life Bal' },
      { key: 'Training_Hours_Last_90_Days' as const, label: 'Training Hrs' },
    ];

    const z: number[][] = [];
    for (let i = 0; i < vars.length; i++) {
      const row: number[] = [];
      for (let j = 0; j < vars.length; j++) {
        const xs: number[] = [];
        const ys: number[] = [];
        for (const r of filteredHistoricalEligible) {
          const vx = r[vars[i].key];
          const vy = r[vars[j].key];
          if (vx !== null && vy !== null) {
            xs.push(vx);
            ys.push(vy);
          }
        }
        row.push(Number(pearsonCorrelation(xs, ys).toFixed(2)));
      }
      z.push(row);
    }

    return {
      labels: vars.map((v) => v.label),
      z,
    };
  }, [filteredHistoricalEligible]);

  const fetchExecutiveBrief = useCallback(async () => {
    setAiLoading(true);
    setAiError(null);
    try {
      const topDept =
        deptAttrition.length > 0 ? deptAttrition[deptAttrition.length - 1] : null;
      const context = {
        activeFilterScope: filters,
        snapshotReferenceDate: dataset.referenceDate,
        activeWorkforceCount: kpis.activeCount,
        recentResignationsCount: kpis.recentExitCount,
        recentResignationsRoles: filteredRecentExits.map((r) => ({
          department: r.Department,
          role: r.Job_Role,
          location: r.Work_Location,
          exitDate: r.Exit_Date,
          satisfaction: r.Job_Satisfaction_Score,
          managerSupport: r.Manager_Support_Score,
        })),
        historical90DayAttritionRatePct: Number((kpis.histRate * 100).toFixed(1)),
        historicalEligibleCount: kpis.histTotal,
        averageActiveSatisfactionOutOf5: Number(kpis.avgSat.toFixed(2)),
        averageActiveMonthlyOvertimeHours: Number(kpis.avgOvertime.toFixed(1)),
        expectedDeparturesNext90Days: Number(kpis.expectedDepartures90.toFixed(1)),
        expectedDepartures95CI: [
          Number(kpis.ciLow.toFixed(1)),
          Number(kpis.ciHigh.toFixed(1)),
        ],
        estimated90DayReplacementCostCAD: Math.round(kpis.expectedCost90),
        highestHistoricalAttritionDepartment: topDept,
        topAttritionCorrelationsWith90dExit: correlationMatrix.labels
          .slice(1)
          .map((lbl, idx) => ({
            variable: lbl,
            pearsonR: correlationMatrix.z[0][idx + 1],
          })),
      };

      const res = await fetch('/api/ai/executive-summary', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ context }),
      });

      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `Request failed (${res.status})`);
      }
      setAiSummary(data as ExecutiveAISummary);
    } catch (err: unknown) {
      setAiError(err instanceof Error ? err.message : String(err));
    } finally {
      setAiLoading(false);
    }
  }, [
    filters,
    dataset.referenceDate,
    kpis,
    filteredRecentExits,
    deptAttrition,
    correlationMatrix,
  ]);

  useEffect(() => {
    void fetchExecutiveBrief();
  }, []);

  const locationColors = ['#FF6B00', '#06B6D4', '#8B5CF6', '#10B981'];

  return (
    <div className="space-y-6">
      {/* Filter Bar */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-4">
        <div className="flex flex-wrap items-end gap-4">
          <div className="min-w-[170px] flex-1">
            <label
              htmlFor="filter-dept"
              className="block text-xs font-medium text-neutral-500 dark:text-neutral-400 mb-1.5"
            >
              Department
            </label>
            <select
              id="filter-dept"
              value={filters.department}
              onChange={(e) =>
                setFilters((prev) => ({ ...prev, department: e.target.value }))
              }
              className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Departments</option>
              {dataset.filterOptions.departments.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-[180px] flex-1">
            <label
              htmlFor="filter-role"
              className="block text-xs font-medium text-neutral-500 dark:text-neutral-400 mb-1.5"
            >
              Job Role
            </label>
            <select
              id="filter-role"
              value={filters.jobRole}
              onChange={(e) =>
                setFilters((prev) => ({ ...prev, jobRole: e.target.value }))
              }
              className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Job Roles</option>
              {dataset.filterOptions.jobRoles.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-[160px] flex-1">
            <label
              htmlFor="filter-loc"
              className="block text-xs font-medium text-neutral-500 dark:text-neutral-400 mb-1.5"
            >
              Work Location
            </label>
            <select
              id="filter-loc"
              value={filters.workLocation}
              onChange={(e) =>
                setFilters((prev) => ({ ...prev, workLocation: e.target.value }))
              }
              className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Locations</option>
              {dataset.filterOptions.workLocations.map((l) => (
                <option key={l} value={l}>
                  {l}
                </option>
              ))}
            </select>
          </div>

          <div className="min-w-[150px] flex-1">
            <label
              htmlFor="filter-shift"
              className="block text-xs font-medium text-neutral-500 dark:text-neutral-400 mb-1.5"
            >
              Shift Pattern
            </label>
            <select
              id="filter-shift"
              value={filters.shiftPattern}
              onChange={(e) =>
                setFilters((prev) => ({ ...prev, shiftPattern: e.target.value }))
              }
              className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
            >
              <option value="All">All Shifts</option>
              {dataset.filterOptions.shiftPatterns.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </div>

          {hasActiveFilter && (
            <button
              type="button"
              onClick={() =>
                setFilters({
                  department: 'All',
                  jobRole: 'All',
                  workLocation: 'All',
                  shiftPattern: 'All',
                })
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 px-3.5 py-2 text-sm font-medium text-neutral-700 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Filters
            </button>
          )}
        </div>
      </section>

      {/* 7 KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Total Active Employees
          </p>
          <p className="mt-2 text-3xl font-bold font-display tabular-nums text-neutral-900 dark:text-white">
            {kpis.activeCount}
          </p>
          <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400 tabular-nums">
            Snapshot 1 Dec 2026 · Current roster
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Recent Employee Resignations
          </p>
          <p className="mt-2 text-3xl font-bold font-display tabular-nums text-[#FF6B00]">
            {kpis.recentExitCount}
          </p>
          <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400">
            Voluntary exits · Last 30 days
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Historical 90-Day Attrition Rate
          </p>
          <p className="mt-2 text-3xl font-bold font-display tabular-nums text-neutral-900 dark:text-white">
            {(kpis.histRate * 100).toFixed(1)}%
          </p>
          <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400 tabular-nums">
            {kpis.histExits} exits of {kpis.histTotal} eligible cohorts
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Average Employee Satisfaction
          </p>
          <p className="mt-2 text-3xl font-bold font-display tabular-nums text-neutral-900 dark:text-white">
            {kpis.activeCount > 0 ? kpis.avgSat.toFixed(2) : '—'}
            <span className="text-base font-normal text-neutral-400"> / 5.0</span>
          </p>
          <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400">
            Current active workforce mean
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Average Monthly Overtime
          </p>
          <p className="mt-2 text-3xl font-bold font-display tabular-nums text-neutral-900 dark:text-white">
            {kpis.activeCount > 0 ? kpis.avgOvertime.toFixed(1) : '—'}
            <span className="text-base font-normal text-neutral-400"> hrs</span>
          </p>
          <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400">
            Last 30 days · Current active roster
          </p>
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Expected Departures (Next 90 Days)
          </p>
          <p className="mt-2 text-3xl font-bold font-display tabular-nums text-[#FF6B00]">
            {kpis.expectedDepartures90.toFixed(1)}
          </p>
          <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400 tabular-nums">
            95% model uncertainty: {kpis.ciLow.toFixed(1)}–{kpis.ciHigh.toFixed(1)}
          </p>
        </div>

        <div className="sm:col-span-2 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400">
            Estimated 90-Day Replacement Cost Exposure
          </p>
          <p className="mt-2 text-3xl font-bold font-display tabular-nums text-neutral-900 dark:text-white">
            {formatCAD(kpis.expectedCost90)}
          </p>
          <p className="mt-1.5 text-xs text-neutral-500 dark:text-neutral-400 tabular-nums">
            95% CI: {formatCAD(kpis.costCiLow)} – {formatCAD(kpis.costCiHigh)} · Probability-weighted exposure
          </p>
        </div>
      </section>

      {/* AI Executive Brief */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-neutral-100 dark:border-neutral-800 pb-4">
          <div>
            <h2 className="text-base font-semibold font-display text-neutral-900 dark:text-white">
              Executive Workforce Brief
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Gemini synthesis grounded in filtered Forge Oil &amp; Gas metrics · Synthetic demo dataset
            </p>
          </div>
          <button
            type="button"
            onClick={() => void fetchExecutiveBrief()}
            disabled={aiLoading}
            className="inline-flex items-center gap-2 rounded-lg bg-[#FF6B00] hover:bg-[#FF8C42] disabled:opacity-60 px-4 py-2 text-xs font-semibold text-white transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {aiLoading ? (
              <RefreshCw className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Sparkles className="w-3.5 h-3.5" />
            )}
            {aiLoading
              ? 'Generating Brief...'
              : hasActiveFilter
                ? 'Analyze Filtered View'
                : 'Refresh AI Brief'}
          </button>
        </div>

        {aiError && (
          <div className="mt-4 flex items-start gap-2.5 rounded-lg border border-amber-300 dark:border-amber-800 bg-amber-50/70 dark:bg-amber-950/30 p-3.5 text-sm text-amber-900 dark:text-amber-200">
            <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
            <div>
              <p className="font-medium">AI Executive Brief Unavailable</p>
              <p className="text-xs mt-0.5 opacity-90">{aiError}</p>
            </div>
          </div>
        )}

        {aiLoading && !aiSummary && (
          <div className="mt-4 space-y-3 animate-pulse">
            <div className="h-5 w-3/4 rounded bg-neutral-200 dark:bg-neutral-800" />
            <div className="h-4 w-full rounded bg-neutral-100 dark:bg-neutral-800/70" />
            <div className="h-4 w-5/6 rounded bg-neutral-100 dark:bg-neutral-800/70" />
          </div>
        )}

        {aiSummary && (
          <div className="mt-4 space-y-4">
            <p className="text-base font-medium text-neutral-900 dark:text-neutral-100 leading-relaxed">
              {aiSummary.headline}
            </p>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div>
                <h3 className="text-xs font-semibold tracking-wide text-neutral-500 dark:text-neutral-400 mb-2">
                  Key Observed Findings
                </h3>
                <ul className="space-y-2 text-sm text-neutral-700 dark:text-neutral-300">
                  {aiSummary.keyFindings.map((item, idx) => (
                    <li key={idx} className="flex items-start gap-2">
                      <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-[#FF6B00] shrink-0" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>
              <div>
                <h3 className="text-xs font-semibold tracking-wide text-neutral-500 dark:text-neutral-400 mb-2">
                  Supportive Workforce Recommendations
                </h3>
                <ul className="space-y-2 text-sm text-neutral-700 dark:text-neutral-300">
                  {aiSummary.recommendations.map((item, idx) => (
                    <li key={idx} className="flex items-start gap-2">
                      <ArrowRight className="w-3.5 h-3.5 mt-1 text-emerald-600 dark:text-emerald-400 shrink-0" />
                      <span>{item}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </div>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 border-t border-neutral-100 dark:border-neutral-800 pt-3">
              Methodological note: {aiSummary.caveat}
            </p>
          </div>
        )}
      </section>

      {/* Row 1 of Charts: Trends & Attrition by Department */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Historical 90-Day Attrition Trends by Snapshot Cohort
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Cohort exit rate (%) and snapshot sample count · Snapshot cohorts are not monthly headcounts
            </p>
          </div>
          {trendData.dates.length === 0 ? (
            <div className="h-[300px] flex items-center justify-center text-sm text-neutral-500">
              No eligible historical records match the active filters.
            </div>
          ) : (
            <PlotlyChart
              isDark={isDark}
              height={300}
              data={[
                {
                  type: 'bar',
                  x: trendData.dates,
                  y: trendData.counts,
                  name: 'Cohort Sample Size (n)',
                  yaxis: 'y2',
                  marker: { color: isDark ? 'rgba(161,161,170,0.22)' : 'rgba(23,23,23,0.12)' },
                  hovertemplate: '%{x}<br>Cohort n: %{y}<extra></extra>',
                },
                {
                  type: 'scatter',
                  mode: 'lines+markers',
                  x: trendData.dates,
                  y: trendData.rates,
                  name: '90-Day Attrition (%)',
                  line: { color: '#FF6B00', width: 2.5 },
                  marker: { color: '#FF6B00', size: 6 },
                  customdata: trendData.exits,
                  hovertemplate:
                    '%{x}<br>90d Attrition: %{y:.1f}%<br>Exits: %{customdata}<extra></extra>',
                },
              ]}
              layout={{
                margin: { t: 20, r: 48, b: 44, l: 48 },
                legend: { orientation: 'h', y: 1.12, x: 0 },
                xaxis: { title: { text: 'Snapshot Date' } },
                yaxis: { title: { text: 'Attrition Rate (%)' }, rangemode: 'tozero' },
                yaxis2: {
                  title: { text: 'Cohort Size' },
                  overlaying: 'y',
                  side: 'right',
                  showgrid: false,
                  rangemode: 'tozero',
                },
              }}
            />
          )}
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Historical 90-Day Attrition Rate by Department
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Eligible historical follow-up cohorts ({kpis.histTotal} records)
            </p>
          </div>
          {deptAttrition.length === 0 ? (
            <div className="h-[300px] flex items-center justify-center text-sm text-neutral-500">
              No departmental records match the active filters.
            </div>
          ) : (
            <PlotlyChart
              isDark={isDark}
              height={300}
              data={[
                {
                  type: 'bar',
                  orientation: 'h',
                  y: deptAttrition.map((d) => d.dept),
                  x: deptAttrition.map((d) => d.rate),
                  marker: {
                    color: deptAttrition.map((d) =>
                      d.rate >= 33 ? '#FF6B00' : d.rate >= 27 ? '#FF8C42' : '#06B6D4',
                    ),
                  },
                  text: deptAttrition.map((d) => `${d.rate.toFixed(1)}%`),
                  textposition: 'outside',
                  customdata: deptAttrition.map((d) => [d.exits, d.total]),
                  hovertemplate:
                    '%{y}<br>Attrition: %{x:.1f}%<br>Exits: %{customdata[0]} / %{customdata[1]}<extra></extra>',
                },
              ]}
              layout={{
                margin: { t: 16, r: 44, b: 40, l: 130 },
                xaxis: {
                  title: { text: '90-Day Attrition Rate (%)' },
                  range: [0, Math.max(45, ...deptAttrition.map((d) => d.rate + 8))],
                },
                yaxis: { automargin: true },
              }}
            />
          )}
        </div>
      </section>

      {/* Row 2 of Charts: Satisfaction vs Attrition & Overtime x Workload */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Job Satisfaction vs. Historical Attrition
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Observed 90-day attrition rate across satisfaction scores (1 = Very Low, 5 = Very High)
            </p>
          </div>
          <PlotlyChart
            isDark={isDark}
            height={300}
            data={[
              {
                type: 'bar',
                x: satisfactionData.map((s) => `Score ${s.score}`),
                y: satisfactionData.map((s) => s.rate),
                name: '90d Attrition Rate (%)',
                marker: {
                  color: ['#EF4444', '#FF6B00', '#F59E0B', '#06B6D4', '#10B981'],
                },
                customdata: satisfactionData.map((s) => [s.exits, s.total]),
                text: satisfactionData.map((s) => `${s.rate}%`),
                textposition: 'outside',
                hovertemplate:
                  '%{x}<br>Attrition Rate: %{y:.1f}%<br>Exits: %{customdata[0]} / %{customdata[1]}<extra></extra>',
              },
            ]}
            layout={{
              margin: { t: 24, r: 20, b: 40, l: 48 },
              yaxis: {
                title: { text: '90-Day Attrition (%)' },
                range: [0, Math.max(55, ...satisfactionData.map((s) => s.rate + 10))],
              },
            }}
          />
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Overtime &amp; Workload Attrition Matrix
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Historical 90-day attrition rate (%) by monthly overtime bracket and workload score
            </p>
          </div>
          <PlotlyChart
            isDark={isDark}
            height={300}
            data={[
              {
                type: 'heatmap',
                x: overtimeWorkload.xLabels,
                y: overtimeWorkload.yLabels,
                z: overtimeWorkload.z,
                text: overtimeWorkload.text as unknown as string[],
                texttemplate: '%{text}',
                colorscale: [
                  [0, '#10B981'],
                  [0.35, '#F59E0B'],
                  [0.7, '#FF6B00'],
                  [1, '#DC2626'],
                ],
                zmin: 0,
                zmax: 60,
                colorbar: { title: { text: 'Attr %' }, thickness: 14 },
                hovertemplate:
                  '%{y} · %{x}<br>Attrition: %{text}<extra></extra>',
              },
            ]}
            layout={{
              margin: { t: 16, r: 24, b: 44, l: 96 },
              xaxis: { title: { text: 'Monthly Overtime (Last 30 Days)' } },
            }}
          />
        </div>
      </section>

      {/* Row 3 of Charts: Retention Factors & Departmental Workforce Distribution */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Employee Retention vs. Attrition Profile Factors
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Normalized % of scale maximum comparing Retained vs. Resigned cohorts (hover for raw averages)
            </p>
          </div>
          <PlotlyChart
            isDark={isDark}
            height={320}
            data={[
              {
                type: 'bar',
                orientation: 'h',
                name: 'Retained (Active at Follow-up)',
                y: retentionFactors.map((f) => f.label),
                x: retentionFactors.map((f) => f.retainedPctScale),
                marker: { color: '#10B981' },
                customdata: retentionFactors.map((f) => f.retainedRaw),
                hovertemplate: '%{y}<br>Retained Avg: %{customdata} (%{x}% of scale)<extra></extra>',
              },
              {
                type: 'bar',
                orientation: 'h',
                name: 'Resigned Within 90 Days',
                y: retentionFactors.map((f) => f.label),
                x: retentionFactors.map((f) => f.resignedPctScale),
                marker: { color: '#FF6B00' },
                customdata: retentionFactors.map((f) => f.resignedRaw),
                hovertemplate: '%{y}<br>Resigned Avg: %{customdata} (%{x}% of scale)<extra></extra>',
              },
            ]}
            layout={{
              barmode: 'group',
              margin: { t: 24, r: 20, b: 40, l: 150 },
              legend: { orientation: 'h', y: 1.12, x: 0 },
              xaxis: { title: { text: '% of Metric Scale' }, range: [0, 100] },
              yaxis: { automargin: true },
            }}
          />
        </div>

        <div className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Active Workforce Distribution by Department &amp; Location
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Current active employees ({filteredCurrent.length}) across Alberta operations
            </p>
          </div>
          {deptDistribution.depts.length === 0 ? (
            <div className="h-[320px] flex items-center justify-center text-sm text-neutral-500">
              No active employees match the selected filters.
            </div>
          ) : (
            <PlotlyChart
              isDark={isDark}
              height={320}
              data={deptDistribution.series.map((s, idx) => ({
                type: 'bar',
                name: s.location,
                x: deptDistribution.depts,
                y: s.counts,
                marker: { color: locationColors[idx % locationColors.length] },
                hovertemplate: `${s.location} · %{x}<br>Active Staff: %{y}<extra></extra>`,
              }))}
              layout={{
                barmode: 'stack',
                margin: { t: 24, r: 20, b: 78, l: 48 },
                legend: { orientation: 'h', y: 1.12, x: 0 },
                xaxis: { tickangle: -25 },
                yaxis: { title: { text: 'Active Employees' } },
              }}
            />
          )}
        </div>
      </section>

      {/* Row 4: Correlation Heatmap + Recent Exits Table */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-7 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5">
          <div className="mb-2">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Workforce Variable Correlation Heat Map
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Pearson r coefficients on historical records · Associations do not establish direct causation
            </p>
          </div>
          <PlotlyChart
            isDark={isDark}
            height={360}
            data={[
              {
                type: 'heatmap',
                x: correlationMatrix.labels,
                y: correlationMatrix.labels,
                z: correlationMatrix.z,
                zmin: -1,
                zmax: 1,
                colorscale: [
                  [0, '#06B6D4'],
                  [0.5, isDark ? '#27272A' : '#F4F4F5'],
                  [1, '#FF6B00'],
                ],
                text: correlationMatrix.z.map((row) =>
                  row.map((val) => val.toFixed(2)),
                ) as unknown as string[],
                texttemplate: '%{text}',
                colorbar: { title: { text: 'r' }, thickness: 14 },
                hovertemplate: '%{y} vs %{x}<br>Pearson r = %{z:.2f}<extra></extra>',
              },
            ]}
            layout={{
              margin: { t: 16, r: 20, b: 84, l: 110 },
              xaxis: { tickangle: -30 },
              yaxis: { autorange: 'reversed' },
            }}
          />
        </div>

        <div className="xl:col-span-5 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 flex flex-col">
          <div className="mb-3">
            <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
              Recent Resignations (Last 30 Days)
            </h3>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Separated from current roster · Triggered leadership review
            </p>
          </div>

          {filteredRecentExits.length === 0 ? (
            <div className="flex-1 flex items-center justify-center text-sm text-neutral-500 py-10">
              No recent exits match the current filter selection.
            </div>
          ) : (
            <div className="overflow-x-auto flex-1">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-neutral-200 dark:border-neutral-800 text-neutral-500 dark:text-neutral-400">
                    <th className="py-2.5 pr-3 font-medium">Role &amp; Dept</th>
                    <th className="py-2.5 px-2 font-medium">Location</th>
                    <th className="py-2.5 px-2 font-medium">Exit Date</th>
                    <th className="py-2.5 px-2 font-medium text-right">Sat / Mgr</th>
                    <th className="py-2.5 pl-2 font-medium text-right">Repl. Cost</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-neutral-100 dark:divide-neutral-800">
                  {filteredRecentExits.map((r) => (
                    <tr
                      key={r.Employee_ID}
                      className="hover:bg-neutral-50 dark:hover:bg-neutral-900/50 transition-colors"
                    >
                      <td className="py-3 pr-3">
                        <div className="font-medium text-neutral-900 dark:text-neutral-100">
                          {r.Job_Role}
                        </div>
                        <div className="text-neutral-500 dark:text-neutral-400">
                          {r.Department} · {r.Employee_ID}
                        </div>
                      </td>
                      <td className="py-3 px-2 text-neutral-700 dark:text-neutral-300">
                        {r.Work_Location}
                      </td>
                      <td className="py-3 px-2 font-mono tabular-nums text-neutral-700 dark:text-neutral-300">
                        {r.Exit_Date || '—'}
                      </td>
                      <td className="py-3 px-2 text-right font-mono tabular-nums text-neutral-700 dark:text-neutral-300">
                        {r.Job_Satisfaction_Score ?? '—'} / {r.Manager_Support_Score ?? '—'}
                      </td>
                      <td className="py-3 pl-2 text-right font-mono tabular-nums font-medium text-neutral-900 dark:text-neutral-100">
                        {formatCAD(r.Estimated_Replacement_Cost_CAD ?? 0)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <div className="mt-4 pt-3 border-t border-neutral-100 dark:border-neutral-800 text-xs text-neutral-500 dark:text-neutral-400">
            Note: Historical snapshot cohorts represent point-in-time follow-up windows (2024–2026) and should not be interpreted as monthly headcount time series.
          </div>
        </div>
      </section>
    </div>
  );
};
