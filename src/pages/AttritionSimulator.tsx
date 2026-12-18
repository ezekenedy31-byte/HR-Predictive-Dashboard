import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import { formatCAD } from '../data/csvLoader';
import { simulateSingleProfile } from '../ml/mlPipeline';
import type {
  HypotheticalProfile,
  MLBundle,
  ParsedDataset,
  SimulationResult,
  SimulatorAIExplanation,
} from '../types/workforce';

interface AttritionSimulatorProps {
  dataset: ParsedDataset;
  mlBundle: MLBundle;
}

interface SamplePreset {
  id: string;
  name: string;
  subtitle: string;
  profile: HypotheticalProfile;
}

const SAMPLE_PROFILES: SamplePreset[] = [
  {
    id: 'high-strain-field',
    name: 'High-Strain Field Technician',
    subtitle: 'Fort McMurray · Night Shift · High Overtime',
    profile: {
      Department: 'Maintenance',
      Job_Role: 'Maintenance Technician',
      Work_Location: 'Fort McMurray',
      Work_Arrangement: 'Field',
      Shift_Pattern: 'Night',
      Employment_Type: 'Permanent',
      Tenure_Months: 36,
      Annual_Salary_CAD: 94000,
      Overtime_Hours_Last_30_Days: 27,
      Workload_Score: 5,
      Job_Satisfaction_Score: 1,
      Work_Life_Balance_Score: 2,
      Manager_Support_Score: 2,
      Engagement_Score: 41,
      Performance_Rating: 4,
      Training_Hours_Last_90_Days: 12,
      Absence_Days_Last_90_Days: 4,
      Months_Since_Last_Promotion: 34,
    },
  },
  {
    id: 'mid-tenure-analyst',
    name: 'Mid-Tenure Calgary Analyst',
    subtitle: 'Calgary · Day Shift · Moderate Workload',
    profile: {
      Department: 'Finance',
      Job_Role: 'Financial Analyst',
      Work_Location: 'Calgary',
      Work_Arrangement: 'Office',
      Shift_Pattern: 'Day',
      Employment_Type: 'Permanent',
      Tenure_Months: 68,
      Annual_Salary_CAD: 118000,
      Overtime_Hours_Last_30_Days: 16,
      Workload_Score: 3,
      Job_Satisfaction_Score: 3,
      Work_Life_Balance_Score: 3,
      Manager_Support_Score: 3,
      Engagement_Score: 64,
      Performance_Rating: 4,
      Training_Hours_Last_90_Days: 24,
      Absence_Days_Last_90_Days: 2,
      Months_Since_Last_Promotion: 28,
    },
  },
  {
    id: 'supported-senior-eng',
    name: 'Supported Senior Engineer',
    subtitle: 'Calgary · Day Shift · High Support',
    profile: {
      Department: 'Engineering',
      Job_Role: 'Project Engineer',
      Work_Location: 'Calgary',
      Work_Arrangement: 'Office',
      Shift_Pattern: 'Day',
      Employment_Type: 'Permanent',
      Tenure_Months: 112,
      Annual_Salary_CAD: 146000,
      Overtime_Hours_Last_30_Days: 6,
      Workload_Score: 2,
      Job_Satisfaction_Score: 5,
      Work_Life_Balance_Score: 4,
      Manager_Support_Score: 5,
      Engagement_Score: 91,
      Performance_Rating: 5,
      Training_Hours_Last_90_Days: 42,
      Absence_Days_Last_90_Days: 1,
      Months_Since_Last_Promotion: 14,
    },
  },
];

export const AttritionSimulator: React.FC<AttritionSimulatorProps> = ({
  dataset,
  mlBundle,
}) => {
  const [selectedPresetId, setSelectedPresetId] = useState<string>(
    SAMPLE_PROFILES[0].id,
  );
  const [profile, setProfile] = useState<HypotheticalProfile>(
    SAMPLE_PROFILES[0].profile,
  );
  const [result, setResult] = useState<SimulationResult>(() =>
    simulateSingleProfile(SAMPLE_PROFILES[0].profile, mlBundle),
  );
  const [isDirty, setIsDirty] = useState(false);

  const [aiExplanation, setAiExplanation] =
    useState<SimulatorAIExplanation | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  const requestAIExplanation = useCallback(
    async (prof: HypotheticalProfile, sim: SimulationResult) => {
      setAiLoading(true);
      setAiError(null);
      try {
        const payload = {
          hypotheticalProfile: prof,
          predictions: {
            resignationProb30DaysPct:
              sim.prob30 !== null ? Number((sim.prob30 * 100).toFixed(1)) : null,
            resignationProb60DaysPct:
              sim.prob60 !== null ? Number((sim.prob60 * 100).toFixed(1)) : null,
            resignationProb90DaysPct: Number((sim.prob90 * 100).toFixed(1)),
            retentionProb90DaysPct: Number((sim.retention90 * 100).toFixed(1)),
            riskBand: sim.riskBand,
            mostLikelyResignationWindow: sim.mostLikelyWindowLabel,
          },
          topModelDrivers: sim.topFactors.slice(0, 6).map((f) => ({
            factor: f.label,
            direction: f.direction,
            logOddsContribution: Number(f.contribution.toFixed(3)),
          })),
          recommendedSupportiveInterventions: sim.interventions,
        };

        const res = await fetch('/api/ai/simulator-explanation', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ payload }),
        });

        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `Request failed (${res.status})`);
        }
        setAiExplanation(data as SimulatorAIExplanation);
      } catch (err: unknown) {
        setAiError(err instanceof Error ? err.message : String(err));
      } finally {
        setAiLoading(false);
      }
    },
    [],
  );

  // Run prediction when dataset/model updates
  useEffect(() => {
    const initialRes = simulateSingleProfile(profile, mlBundle);
    setResult(initialRes);
  }, [mlBundle]);

  const handlePredict = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    const nextRes = simulateSingleProfile(profile, mlBundle);
    setResult(nextRes);
    setIsDirty(false);
    void requestAIExplanation(profile, nextRes);
  };

  const handlePresetSelect = (preset: SamplePreset) => {
    setSelectedPresetId(preset.id);
    setProfile(preset.profile);
    const nextRes = simulateSingleProfile(preset.profile, mlBundle);
    setResult(nextRes);
    setIsDirty(false);
    void requestAIExplanation(preset.profile, nextRes);
  };

  const updateField = <K extends keyof HypotheticalProfile>(
    key: K,
    value: HypotheticalProfile[K],
  ) => {
    setProfile((prev) => ({ ...prev, [key]: value }));
    setIsDirty(true);
  };

  // Animated circular gauge geometry
  const radius = 62;
  const circumference = 2 * Math.PI * radius;
  const clampedProb = Math.min(1, Math.max(0, result.prob90));
  const strokeOffset = circumference * (1 - clampedProb);

  const gaugeColor =
    result.riskBand === 'High'
      ? '#DC2626'
      : result.riskBand === 'Elevated'
        ? '#FF6B00'
        : result.riskBand === 'Moderate'
          ? '#F59E0B'
          : '#10B981';

  return (
    <div className="space-y-6">
      {/* Ethical Guardrail & Sample Profile Selector */}
      <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-5 space-y-4">
        <div className="flex items-start gap-3 text-xs text-neutral-600 dark:text-neutral-400">
          <ShieldCheck className="w-4 h-4 text-[#FF6B00] shrink-0 mt-0.5" />
          <p>
            <span className="font-semibold text-neutral-900 dark:text-neutral-100">
              Hypothetical Scenario &amp; Strategy Use Only:
            </span>{' '}
            This simulator is restricted to hypothetical employee profiles and retention strategy exploration. It must not be used to rank identifiable employees or make adverse employment decisions.
          </p>
        </div>

        <div className="border-t border-neutral-100 dark:border-neutral-800 pt-4">
          <p className="text-xs font-medium text-neutral-500 dark:text-neutral-400 mb-2.5">
            Preloaded Demonstration Profiles
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            {SAMPLE_PROFILES.map((preset) => {
              const active = selectedPresetId === preset.id && !isDirty;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handlePresetSelect(preset)}
                  className={`text-left rounded-lg border p-3.5 transition-colors cursor-pointer ${
                    active
                      ? 'border-[#FF6B00] bg-[#FFF0E5]/70 dark:bg-[#FF6B00]/10'
                      : 'border-neutral-200 dark:border-neutral-800 hover:bg-neutral-50 dark:hover:bg-neutral-900/50'
                  }`}
                >
                  <div className="text-sm font-semibold text-neutral-900 dark:text-white">
                    {preset.name}
                  </div>
                  <div className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                    {preset.subtitle}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* Main Two-Column Simulator Layout */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Input Form */}
        <form
          onSubmit={handlePredict}
          className="xl:col-span-6 rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6 space-y-6"
        >
          <div className="border-b border-neutral-100 dark:border-neutral-800 pb-3">
            <h2 className="text-base font-semibold font-display text-neutral-900 dark:text-white">
              Hypothetical Employee Profile
            </h2>
            <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
              Adjust organizational, compensation, and workplace experience inputs
            </p>
          </div>

          {/* Organizational Dropdowns */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label
                htmlFor="sim-dept"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Department
              </label>
              <select
                id="sim-dept"
                value={profile.Department}
                onChange={(e) => updateField('Department', e.target.value)}
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {dataset.filterOptions.departments.map((d) => (
                  <option key={d} value={d}>
                    {d}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="sim-role"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Job Role
              </label>
              <select
                id="sim-role"
                value={profile.Job_Role}
                onChange={(e) => updateField('Job_Role', e.target.value)}
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {dataset.filterOptions.jobRoles.map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="sim-loc"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Work Location
              </label>
              <select
                id="sim-loc"
                value={profile.Work_Location}
                onChange={(e) => updateField('Work_Location', e.target.value)}
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {dataset.filterOptions.workLocations.map((l) => (
                  <option key={l} value={l}>
                    {l}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="sim-shift"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Shift Pattern
              </label>
              <select
                id="sim-shift"
                value={profile.Shift_Pattern}
                onChange={(e) => updateField('Shift_Pattern', e.target.value)}
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {dataset.filterOptions.shiftPatterns.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="sim-arr"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Work Arrangement
              </label>
              <select
                id="sim-arr"
                value={profile.Work_Arrangement}
                onChange={(e) => updateField('Work_Arrangement', e.target.value)}
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {dataset.filterOptions.workArrangements.map((a) => (
                  <option key={a} value={a}>
                    {a}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label
                htmlFor="sim-emp-type"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Employment Type
              </label>
              <select
                id="sim-emp-type"
                value={profile.Employment_Type}
                onChange={(e) => updateField('Employment_Type', e.target.value)}
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              >
                {dataset.filterOptions.employmentTypes.map((et) => (
                  <option key={et} value={et}>
                    {et}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Numeric Inputs */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <label
                htmlFor="sim-salary"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Annual Salary (CAD)
              </label>
              <input
                id="sim-salary"
                type="number"
                min={50000}
                max={250000}
                step={1000}
                value={profile.Annual_Salary_CAD}
                onChange={(e) =>
                  updateField('Annual_Salary_CAD', Number(e.target.value) || 0)
                }
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm font-mono tabular-nums text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>

            <div>
              <label
                htmlFor="sim-tenure"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Tenure (Months)
              </label>
              <input
                id="sim-tenure"
                type="number"
                min={1}
                max={360}
                value={profile.Tenure_Months}
                onChange={(e) =>
                  updateField('Tenure_Months', Number(e.target.value) || 0)
                }
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm font-mono tabular-nums text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>

            <div>
              <label
                htmlFor="sim-promo"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Months Since Promotion
              </label>
              <input
                id="sim-promo"
                type="number"
                min={0}
                max={120}
                value={profile.Months_Since_Last_Promotion}
                onChange={(e) =>
                  updateField(
                    'Months_Since_Last_Promotion',
                    Number(e.target.value) || 0,
                  )
                }
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm font-mono tabular-nums text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>

            <div>
              <label
                htmlFor="sim-training"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Training Hrs (90d)
              </label>
              <input
                id="sim-training"
                type="number"
                min={0}
                max={120}
                value={profile.Training_Hours_Last_90_Days}
                onChange={(e) =>
                  updateField(
                    'Training_Hours_Last_90_Days',
                    Number(e.target.value) || 0,
                  )
                }
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm font-mono tabular-nums text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>

            <div>
              <label
                htmlFor="sim-absence"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Absence Days (90d)
              </label>
              <input
                id="sim-absence"
                type="number"
                min={0}
                max={30}
                value={profile.Absence_Days_Last_90_Days}
                onChange={(e) =>
                  updateField(
                    'Absence_Days_Last_90_Days',
                    Number(e.target.value) || 0,
                  )
                }
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm font-mono tabular-nums text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>

            <div>
              <label
                htmlFor="sim-perf"
                className="block text-xs font-medium text-neutral-600 dark:text-neutral-400 mb-1"
              >
                Performance (1–5)
              </label>
              <input
                id="sim-perf"
                type="number"
                min={1}
                max={5}
                step={1}
                value={profile.Performance_Rating}
                onChange={(e) =>
                  updateField(
                    'Performance_Rating',
                    Math.min(5, Math.max(1, Number(e.target.value) || 1)),
                  )
                }
                className="w-full rounded-lg border border-neutral-200 dark:border-neutral-700 bg-neutral-50 dark:bg-neutral-900 px-3 py-2 text-sm font-mono tabular-nums text-neutral-900 dark:text-neutral-100 focus:outline-none focus:ring-2 focus:ring-[#FF6B00]"
              />
            </div>
          </div>

          {/* Sliders for Working Conditions */}
          <div className="space-y-3.5 pt-2 border-t border-neutral-100 dark:border-neutral-800">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="sim-ot" className="font-medium text-neutral-700 dark:text-neutral-300">
                  Monthly Overtime (Last 30 Days)
                </label>
                <span className="font-mono tabular-nums font-semibold text-[#FF6B00]">
                  {profile.Overtime_Hours_Last_30_Days} hrs
                </span>
              </div>
              <input
                id="sim-ot"
                type="range"
                min={0}
                max={40}
                step={1}
                value={profile.Overtime_Hours_Last_30_Days}
                onChange={(e) =>
                  updateField('Overtime_Hours_Last_30_Days', Number(e.target.value))
                }
                className="w-full forge-slider"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="sim-wl" className="font-medium text-neutral-700 dark:text-neutral-300">
                    Workload Score
                  </label>
                  <span className="font-mono tabular-nums font-semibold">
                    {profile.Workload_Score} / 5
                  </span>
                </div>
                <input
                  id="sim-wl"
                  type="range"
                  min={1}
                  max={5}
                  step={0.5}
                  value={profile.Workload_Score}
                  onChange={(e) =>
                    updateField('Workload_Score', Number(e.target.value))
                  }
                  className="w-full forge-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="sim-sat" className="font-medium text-neutral-700 dark:text-neutral-300">
                    Job Satisfaction
                  </label>
                  <span className="font-mono tabular-nums font-semibold">
                    {profile.Job_Satisfaction_Score} / 5
                  </span>
                </div>
                <input
                  id="sim-sat"
                  type="range"
                  min={1}
                  max={5}
                  step={0.5}
                  value={profile.Job_Satisfaction_Score}
                  onChange={(e) =>
                    updateField('Job_Satisfaction_Score', Number(e.target.value))
                  }
                  className="w-full forge-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="sim-wlb" className="font-medium text-neutral-700 dark:text-neutral-300">
                    Work-Life Balance
                  </label>
                  <span className="font-mono tabular-nums font-semibold">
                    {profile.Work_Life_Balance_Score} / 5
                  </span>
                </div>
                <input
                  id="sim-wlb"
                  type="range"
                  min={1}
                  max={5}
                  step={0.5}
                  value={profile.Work_Life_Balance_Score}
                  onChange={(e) =>
                    updateField('Work_Life_Balance_Score', Number(e.target.value))
                  }
                  className="w-full forge-slider"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <label htmlFor="sim-mgr" className="font-medium text-neutral-700 dark:text-neutral-300">
                    Manager Support
                  </label>
                  <span className="font-mono tabular-nums font-semibold">
                    {profile.Manager_Support_Score} / 5
                  </span>
                </div>
                <input
                  id="sim-mgr"
                  type="range"
                  min={1}
                  max={5}
                  step={0.5}
                  value={profile.Manager_Support_Score}
                  onChange={(e) =>
                    updateField('Manager_Support_Score', Number(e.target.value))
                  }
                  className="w-full forge-slider"
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <label htmlFor="sim-eng" className="font-medium text-neutral-700 dark:text-neutral-300">
                  Employee Engagement Score
                </label>
                <span className="font-mono tabular-nums font-semibold">
                  {profile.Engagement_Score} / 100
                </span>
              </div>
              <input
                id="sim-eng"
                type="range"
                min={10}
                max={100}
                step={1}
                value={profile.Engagement_Score}
                onChange={(e) =>
                  updateField('Engagement_Score', Number(e.target.value))
                }
                className="w-full forge-slider"
              />
            </div>
          </div>

          <div className="pt-2 flex flex-wrap items-center justify-between gap-3">
            <span className="text-xs text-neutral-500 dark:text-neutral-400">
              {isDirty
                ? 'Inputs modified — click predict to recalculate.'
                : 'Showing prediction for current inputs.'}
            </span>
            <button
              type="submit"
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#FF6B00] hover:bg-[#FF8C42] px-6 py-2.5 text-sm font-semibold text-white transition-colors shadow-xs cursor-pointer whitespace-nowrap shrink-0"
            >
              Predict Employee Attrition
            </button>
          </div>
        </form>

        {/* Right: Prediction Results */}
        <div className="xl:col-span-6 space-y-6">
          {/* Gauge + Horizon Probabilities */}
          <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-100 dark:border-neutral-800 pb-3 mb-5">
              <div>
                <h2 className="text-base font-semibold font-display text-neutral-900 dark:text-white">
                  Simulated Retention Outlook
                </h2>
                <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                  {profile.Job_Role} · {profile.Department} · {formatCAD(profile.Annual_Salary_CAD)}/yr
                </p>
              </div>
              <div className="text-xs font-semibold" style={{ color: gaugeColor }}>
                Risk Level: {result.riskBand}
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-12 gap-6 items-center">
              {/* Animated Circular Gauge */}
              <div className="sm:col-span-5 flex flex-col items-center justify-center">
                <div className="relative w-40 h-40 flex items-center justify-center">
                  <svg className="w-40 h-40 -rotate-90" viewBox="0 0 150 150">
                    <circle
                      cx="75"
                      cy="75"
                      r={radius}
                      fill="none"
                      stroke="currentColor"
                      className="text-neutral-200 dark:text-neutral-800"
                      strokeWidth="12"
                    />
                    <circle
                      cx="75"
                      cy="75"
                      r={radius}
                      fill="none"
                      stroke={gaugeColor}
                      strokeWidth="12"
                      strokeLinecap="round"
                      strokeDasharray={circumference}
                      strokeDashoffset={strokeOffset}
                      style={{
                        transition: 'stroke-dashoffset 600ms cubic-bezier(0.16, 1, 0.3, 1), stroke 300ms ease',
                      }}
                    />
                  </svg>
                  <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
                    <span className="text-3xl font-bold font-display tabular-nums text-neutral-900 dark:text-white">
                      {(result.prob90 * 100).toFixed(1)}%
                    </span>
                    <span className="text-[11px] text-neutral-500 dark:text-neutral-400">
                      90-Day Risk
                    </span>
                  </div>
                </div>
                <p className="mt-2 text-xs text-neutral-600 dark:text-neutral-400 tabular-nums">
                  Est. 90-day retention:{' '}
                  <span className="font-semibold text-emerald-600 dark:text-emerald-400">
                    {(result.retention90 * 100).toFixed(1)}%
                  </span>
                </p>
              </div>

              {/* 30 / 60 / 90 Horizon Cards */}
              <div className="sm:col-span-7 space-y-2.5">
                {[
                  {
                    horizon: '30-Day Horizon',
                    exitProb: result.prob30,
                    stayProb: result.retention30,
                  },
                  {
                    horizon: '60-Day Horizon',
                    exitProb: result.prob60,
                    stayProb: result.retention60,
                  },
                  {
                    horizon: '90-Day Horizon',
                    exitProb: result.prob90,
                    stayProb: result.retention90,
                  },
                ].map((h) => (
                  <div
                    key={h.horizon}
                    className="rounded-lg border border-neutral-200 dark:border-neutral-800 px-4 py-2.5"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-medium text-neutral-700 dark:text-neutral-300">
                        {h.horizon}
                      </span>
                      {h.exitProb !== null && h.stayProb !== null ? (
                        <div className="font-mono tabular-nums space-x-3">
                          <span className="text-[#FF6B00] font-semibold">
                            Exit {(h.exitProb * 100).toFixed(1)}%
                          </span>
                          <span className="text-neutral-400">·</span>
                          <span className="text-emerald-600 dark:text-emerald-400 font-semibold">
                            Remain {(h.stayProb * 100).toFixed(1)}%
                          </span>
                        </div>
                      ) : (
                        <span className="text-neutral-400">Insufficient follow-up</span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Forecast Timeline / Cumulative Window Breakdown */}
            <div className="mt-6 pt-5 border-t border-neutral-100 dark:border-neutral-800 space-y-3">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <h3 className="text-xs font-semibold text-neutral-700 dark:text-neutral-300">
                  Cumulative Forecast Timeline
                </h3>
                {result.mostLikelyWindowLabel ? (
                  <span className="text-xs font-medium text-[#FF6B00]">
                    Highest Risk Window: {result.mostLikelyWindowLabel}
                  </span>
                ) : (
                  <span className="text-xs text-neutral-500 dark:text-neutral-400">
                    No concentrated resignation window indicated
                  </span>
                )}
              </div>

              <div className="space-y-2">
                {result.windowBreakdown.map((w) => (
                  <div key={w.label} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span
                        className={
                          w.isModalWindow
                            ? 'font-semibold text-[#FF6B00]'
                            : 'text-neutral-600 dark:text-neutral-400'
                        }
                      >
                        {w.label}
                        {w.isModalWindow ? ' (Primary Window)' : ''}
                      </span>
                      <span className="font-mono tabular-nums font-medium text-neutral-900 dark:text-neutral-100">
                        {(w.probability * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2 w-full rounded-full bg-neutral-100 dark:bg-neutral-800 overflow-hidden">
                      <div
                        className="h-full rounded-full transition-all duration-500"
                        style={{
                          width: `${Math.max(1.5, w.probability * 100)}%`,
                          backgroundColor: w.label.includes('Retained')
                            ? '#10B981'
                            : w.isModalWindow
                              ? '#FF6B00'
                              : '#FF8C42',
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
              {result.consistencyNote && (
                <p className="text-[11px] text-neutral-400">{result.consistencyNote}</p>
              )}
            </div>
          </section>

          {/* Main Workplace Factors + Supportive Interventions */}
          <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6 space-y-5">
            <div>
              <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
                Main Workplace Factors Influencing Prediction
              </h3>
              <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                Log-odds contributions relative to training baseline (Orange = elevates risk, Green = supports retention)
              </p>

              <div className="mt-3 space-y-2">
                {result.topFactors.map((f) => {
                  const pct = Math.min(100, Math.abs(f.contribution) * 65);
                  return (
                    <div key={f.featureKey} className="grid grid-cols-12 items-center gap-2 text-xs">
                      <div className="col-span-5 truncate text-neutral-700 dark:text-neutral-300">
                        {f.label}
                      </div>
                      <div className="col-span-5 h-2 rounded-full bg-neutral-100 dark:bg-neutral-800 overflow-hidden">
                        <div
                          className="h-full rounded-full"
                          style={{
                            width: `${Math.max(6, pct)}%`,
                            backgroundColor:
                              f.direction === 'risk' ? '#FF6B00' : '#10B981',
                          }}
                        />
                      </div>
                      <div
                        className={`col-span-2 text-right font-mono tabular-nums font-medium ${
                          f.direction === 'risk'
                            ? 'text-[#FF6B00]'
                            : 'text-emerald-600 dark:text-emerald-400'
                        }`}
                      >
                        {f.contribution >= 0 ? '+' : ''}
                        {f.contribution.toFixed(2)}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="pt-4 border-t border-neutral-100 dark:border-neutral-800">
              <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white mb-2.5">
                Recommended Supportive Retention Interventions
              </h3>
              <div className="space-y-2.5">
                {result.interventions.map((item, idx) => (
                  <div
                    key={idx}
                    className="rounded-lg border border-neutral-200 dark:border-neutral-800 p-3 text-xs"
                  >
                    <div className="font-semibold text-neutral-900 dark:text-neutral-100 flex items-center gap-1.5">
                      <ArrowRight className="w-3.5 h-3.5 text-[#FF6B00] shrink-0" />
                      {item.title}
                    </div>
                    <p className="mt-1 text-neutral-600 dark:text-neutral-400 leading-relaxed pl-5">
                      {item.rationale}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </section>

          {/* Gemini Plain-Business-Language Explanation */}
          <section className="rounded-xl border border-neutral-200 dark:border-neutral-800 bg-white dark:bg-[#171717] p-6">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-neutral-100 dark:border-neutral-800 pb-3">
              <div>
                <h3 className="text-sm font-semibold font-display text-neutral-900 dark:text-white">
                  AI Plain-Language Advisory
                </h3>
                <p className="text-xs text-neutral-500 dark:text-neutral-400 mt-0.5">
                  Gemini translation of model probabilities and workplace drivers
                </p>
              </div>
              <button
                type="button"
                onClick={() => void requestAIExplanation(profile, result)}
                disabled={aiLoading}
                className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-200 dark:border-neutral-700 px-3 py-1.5 text-xs font-medium text-neutral-800 dark:text-neutral-200 hover:bg-neutral-100 dark:hover:bg-neutral-800 transition-colors disabled:opacity-60 cursor-pointer whitespace-nowrap shrink-0"
              >
                {aiLoading ? (
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Sparkles className="w-3.5 h-3.5 text-[#FF6B00]" />
                )}
                {aiLoading ? 'Explaining...' : 'Explain with AI'}
              </button>
            </div>

            {aiError && (
              <div className="mt-4 flex items-start gap-2 rounded-lg border border-amber-300 dark:border-amber-800 bg-amber-50/70 dark:bg-amber-950/30 p-3 text-xs text-amber-900 dark:text-amber-200">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
                <div>
                  <p className="font-medium">AI Explanation Unavailable</p>
                  <p className="mt-0.5 opacity-90">{aiError}</p>
                </div>
              </div>
            )}

            {!aiExplanation && !aiLoading && !aiError && (
              <p className="mt-4 text-xs text-neutral-500 dark:text-neutral-400">
                Click <span className="font-semibold text-neutral-800 dark:text-neutral-200">Predict Employee Attrition</span> or{' '}
                <span className="font-semibold text-neutral-800 dark:text-neutral-200">Explain with AI</span> to generate a plain-language business summary for this hypothetical profile.
              </p>
            )}

            {aiLoading && !aiExplanation && (
              <div className="mt-4 space-y-2.5 animate-pulse">
                <div className="h-4 w-full rounded bg-neutral-200 dark:bg-neutral-800" />
                <div className="h-4 w-5/6 rounded bg-neutral-100 dark:bg-neutral-800/70" />
                <div className="h-4 w-2/3 rounded bg-neutral-100 dark:bg-neutral-800/70" />
              </div>
            )}

            {aiExplanation && (
              <div className="mt-4 space-y-3 text-sm text-neutral-700 dark:text-neutral-300">
                <p className="leading-relaxed text-neutral-900 dark:text-neutral-100">
                  {aiExplanation.summary}
                </p>
                <p className="text-xs leading-relaxed text-neutral-600 dark:text-neutral-400">
                  {aiExplanation.driverNarrative}
                </p>
                <div>
                  <p className="text-xs font-semibold text-neutral-700 dark:text-neutral-300 mb-1.5">
                    Suggested Supportive Actions
                  </p>
                  <ul className="space-y-1.5 text-xs">
                    {aiExplanation.actionPlan.map((act, i) => (
                      <li key={i} className="flex items-start gap-2">
                        <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-[#FF6B00] shrink-0" />
                        <span>{act}</span>
                      </li>
                    ))}
                  </ul>
                </div>
                <p className="text-[11px] text-neutral-500 dark:text-neutral-400 pt-2 border-t border-neutral-100 dark:border-neutral-800">
                  {aiExplanation.ethicalBoundary}
                </p>
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
};
