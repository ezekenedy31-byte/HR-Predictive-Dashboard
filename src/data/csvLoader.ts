import Papa from 'papaparse';
import type {
  DashboardFilters,
  EmployeeRecord,
  ParsedDataset,
  RecordType,
} from '../types/workforce';

export const DEFAULT_CSV_URL =
  '/assets/aistudio/Forge_Oil_and_Gas_Employee_Attrition__1__c10d79eb.csv';

export const REFERENCE_DATE = '2026-12-01';

const REQUIRED_COLUMNS = [
  'Employee_ID',
  'Record_Type',
  'Snapshot_Date',
  'Department',
  'Job_Role',
  'Work_Location',
  'Work_Arrangement',
  'Shift_Pattern',
  'Employment_Type',
  'Tenure_Months',
  'Annual_Salary_CAD',
  'Overtime_Hours_Last_30_Days',
  'Workload_Score',
  'Job_Satisfaction_Score',
  'Work_Life_Balance_Score',
  'Manager_Support_Score',
  'Engagement_Score',
  'Performance_Rating',
  'Training_Hours_Last_90_Days',
  'Absence_Days_Last_90_Days',
  'Months_Since_Last_Promotion',
  'Estimated_Replacement_Cost_CAD',
  'Attrition_Within_90_Days',
];

export function daysBetween(startIso: string, endIso: string): number | null {
  if (!startIso || !endIso) return null;
  const s = new Date(`${startIso.trim()}T00:00:00Z`);
  const e = new Date(`${endIso.trim()}T00:00:00Z`);
  if (Number.isNaN(s.getTime()) || Number.isNaN(e.getTime())) return null;
  return Math.round((e.getTime() - s.getTime()) / 86400000);
}

function parseNullableNumber(val: unknown): number | null {
  if (val === null || val === undefined) return null;
  const str = String(val).trim();
  if (str === '' || str.toLowerCase() === 'na' || str.toLowerCase() === 'null') {
    return null;
  }
  const num = Number(str);
  return Number.isFinite(num) ? num : null;
}

function parseRecordType(val: unknown): RecordType | null {
  const s = String(val ?? '').trim();
  if (s === 'Historical') return 'Historical';
  if (s === 'Current') return 'Current';
  if (s === 'Recent Exit') return 'Recent Exit';
  return null;
}

export function parseCsvText(csvText: string, sourceName: string): ParsedDataset {
  const parsed = Papa.parse<Record<string, string>>(csvText.trim(), {
    header: true,
    skipEmptyLines: true,
    transformHeader: (h) => h.trim(),
  });

  if (parsed.errors.length > 0 && parsed.data.length === 0) {
    throw new Error(`CSV parsing failed: ${parsed.errors[0].message}`);
  }

  const fields = parsed.meta.fields ?? [];
  const missingCols = REQUIRED_COLUMNS.filter((col) => !fields.includes(col));
  if (missingCols.length > 0) {
    throw new Error(
      `Invalid CSV schema. Missing required column(s): ${missingCols.join(', ')}`,
    );
  }

  const warnings: string[] = [];
  if (parsed.errors.length > 0) {
    warnings.push(
      `${parsed.errors.length} CSV row formatting warning(s) encountered; malformed rows were skipped where possible.`,
    );
  }

  let missingValueCount = 0;
  const allRows: EmployeeRecord[] = [];

  for (const row of parsed.data) {
    const recType = parseRecordType(row.Record_Type);
    if (!recType) {
      warnings.push(`Skipped row with unrecognized Record_Type: "${row.Record_Type ?? ''}".`);
      continue;
    }

    const numericFields: Array<keyof EmployeeRecord> = [
      'Tenure_Months',
      'Annual_Salary_CAD',
      'Overtime_Hours_Last_30_Days',
      'Workload_Score',
      'Job_Satisfaction_Score',
      'Work_Life_Balance_Score',
      'Manager_Support_Score',
      'Engagement_Score',
      'Performance_Rating',
      'Training_Hours_Last_90_Days',
      'Absence_Days_Last_90_Days',
      'Months_Since_Last_Promotion',
    ];

    const record: EmployeeRecord = {
      Employee_ID: String(row.Employee_ID ?? '').trim(),
      Record_Type: recType,
      Snapshot_Date: String(row.Snapshot_Date ?? '').trim(),
      Department: String(row.Department ?? '').trim(),
      Job_Role: String(row.Job_Role ?? '').trim(),
      Work_Location: String(row.Work_Location ?? '').trim(),
      Work_Arrangement: String(row.Work_Arrangement ?? '').trim(),
      Shift_Pattern: String(row.Shift_Pattern ?? '').trim(),
      Employment_Type: String(row.Employment_Type ?? '').trim(),
      Hire_Date: String(row.Hire_Date ?? '').trim(),
      Tenure_Months: parseNullableNumber(row.Tenure_Months),
      Annual_Salary_CAD: parseNullableNumber(row.Annual_Salary_CAD),
      Overtime_Hours_Last_30_Days: parseNullableNumber(row.Overtime_Hours_Last_30_Days),
      Workload_Score: parseNullableNumber(row.Workload_Score),
      Job_Satisfaction_Score: parseNullableNumber(row.Job_Satisfaction_Score),
      Work_Life_Balance_Score: parseNullableNumber(row.Work_Life_Balance_Score),
      Manager_Support_Score: parseNullableNumber(row.Manager_Support_Score),
      Engagement_Score: parseNullableNumber(row.Engagement_Score),
      Performance_Rating: parseNullableNumber(row.Performance_Rating),
      Training_Hours_Last_90_Days: parseNullableNumber(row.Training_Hours_Last_90_Days),
      Absence_Days_Last_90_Days: parseNullableNumber(row.Absence_Days_Last_90_Days),
      Months_Since_Last_Promotion: parseNullableNumber(row.Months_Since_Last_Promotion),
      Estimated_Replacement_Cost_CAD: parseNullableNumber(row.Estimated_Replacement_Cost_CAD),
      Attrition_Within_90_Days: parseNullableNumber(row.Attrition_Within_90_Days),
      Exit_Date: String(row.Exit_Date ?? '').trim(),
      Employment_Status: String(row.Employment_Status ?? '').trim(),
    };

    for (const nf of numericFields) {
      if (record[nf] === null) missingValueCount++;
    }
    if (!record.Department) missingValueCount++;
    if (!record.Job_Role) missingValueCount++;
    if (!record.Work_Location) missingValueCount++;
    if (!record.Shift_Pattern) missingValueCount++;

    allRows.push(record);
  }

  const historical = allRows.filter((r) => r.Record_Type === 'Historical');
  const current = allRows.filter((r) => r.Record_Type === 'Current');
  const recentExits = allRows.filter((r) => r.Record_Type === 'Recent Exit');

  if (historical.length === 0) {
    throw new Error('Dataset contains zero Historical records required for model training.');
  }
  if (current.length === 0) {
    throw new Error('Dataset contains zero Current employee records for workforce forecasting.');
  }

  let eligible90Count = 0;
  let eligible60Count = 0;
  let eligible30Count = 0;

  for (const r of historical) {
    const daysFollowUp = daysBetween(r.Snapshot_Date, REFERENCE_DATE);
    if (daysFollowUp === null) continue;
    const hasOutcome = r.Attrition_Within_90_Days === 0 || r.Attrition_Within_90_Days === 1;
    if (!hasOutcome) continue;

    if (daysFollowUp >= 90) eligible90Count++;
    if (daysFollowUp >= 60) {
      if (r.Attrition_Within_90_Days === 0 || daysBetween(r.Snapshot_Date, r.Exit_Date) !== null) {
        eligible60Count++;
      }
    }
    if (daysFollowUp >= 30) {
      if (r.Attrition_Within_90_Days === 0 || daysBetween(r.Snapshot_Date, r.Exit_Date) !== null) {
        eligible30Count++;
      }
    }
  }

  const uniqueSorted = (vals: string[]) =>
    Array.from(new Set(vals.filter((v) => v.length > 0))).sort((a, b) => a.localeCompare(b));

  return {
    sourceName,
    loadedAt: new Date().toISOString(),
    referenceDate: REFERENCE_DATE,
    allRows,
    historical,
    current,
    recentExits,
    eligible90Count,
    eligible60Count,
    eligible30Count,
    missingValueCount,
    warnings: Array.from(new Set(warnings)),
    filterOptions: {
      departments: uniqueSorted(allRows.map((r) => r.Department)),
      jobRoles: uniqueSorted(allRows.map((r) => r.Job_Role)),
      workLocations: uniqueSorted(allRows.map((r) => r.Work_Location)),
      shiftPatterns: uniqueSorted(allRows.map((r) => r.Shift_Pattern)),
      workArrangements: uniqueSorted(allRows.map((r) => r.Work_Arrangement)),
      employmentTypes: uniqueSorted(allRows.map((r) => r.Employment_Type)),
    },
  };
}

export async function fetchDefaultDataset(): Promise<ParsedDataset> {
  const res = await fetch(DEFAULT_CSV_URL, { cache: 'no-store' });
  if (!res.ok) {
    throw new Error(`Failed to fetch dataset (${res.status} ${res.statusText}).`);
  }
  const text = await res.text();
  return parseCsvText(text, 'Forge_Oil_and_Gas_Employee_Attrition.csv');
}

export function applyDashboardFilters(
  records: EmployeeRecord[],
  filters: DashboardFilters,
): EmployeeRecord[] {
  return records.filter((r) => {
    if (filters.department !== 'All' && r.Department !== filters.department) return false;
    if (filters.jobRole !== 'All' && r.Job_Role !== filters.jobRole) return false;
    if (filters.workLocation !== 'All' && r.Work_Location !== filters.workLocation) return false;
    if (filters.shiftPattern !== 'All' && r.Shift_Pattern !== filters.shiftPattern) return false;
    return true;
  });
}

export function isEligible90(r: EmployeeRecord): boolean {
  if (r.Record_Type !== 'Historical') return false;
  if (r.Attrition_Within_90_Days !== 0 && r.Attrition_Within_90_Days !== 1) return false;
  const followUp = daysBetween(r.Snapshot_Date, REFERENCE_DATE);
  return followUp !== null && followUp >= 90;
}

export function isEligibleHorizon(
  r: EmployeeRecord,
  horizonDays: 30 | 60 | 90,
): { eligible: boolean; outcome: 0 | 1 | null } {
  if (r.Record_Type !== 'Historical') return { eligible: false, outcome: null };
  if (r.Attrition_Within_90_Days !== 0 && r.Attrition_Within_90_Days !== 1) {
    return { eligible: false, outcome: null };
  }
  const followUp = daysBetween(r.Snapshot_Date, REFERENCE_DATE);
  if (followUp === null || followUp < horizonDays) {
    return { eligible: false, outcome: null };
  }

  if (horizonDays === 90) {
    return { eligible: true, outcome: r.Attrition_Within_90_Days as 0 | 1 };
  }

  if (r.Attrition_Within_90_Days === 0) {
    return { eligible: true, outcome: 0 };
  }

  const daysToExit = daysBetween(r.Snapshot_Date, r.Exit_Date);
  if (daysToExit === null || daysToExit < 0) {
    return { eligible: false, outcome: null };
  }
  return { eligible: true, outcome: daysToExit <= horizonDays ? 1 : 0 };
}

export function mean(values: Array<number | null>): number {
  const valid = values.filter((v): v is number => v !== null && Number.isFinite(v));
  if (valid.length === 0) return 0;
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

export function pearsonCorrelation(xs: number[], ys: number[]): number {
  if (xs.length !== ys.length || xs.length < 3) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const my = ys.reduce((a, b) => a + b, 0) / ys.length;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < xs.length; i++) {
    const vx = xs[i] - mx;
    const vy = ys[i] - my;
    num += vx * vy;
    dx += vx * vx;
    dy += vy * vy;
  }
  const denom = Math.sqrt(dx * dy);
  return denom < 1e-12 ? 0 : num / denom;
}

export function formatCAD(value: number): string {
  return new Intl.NumberFormat('en-CA', {
    style: 'currency',
    currency: 'CAD',
    maximumFractionDigits: 0,
  }).format(value);
}
