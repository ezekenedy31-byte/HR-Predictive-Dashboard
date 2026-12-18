export type NavPage = 'dashboard' | 'predictive' | 'simulator';

export type RecordType = 'Historical' | 'Current' | 'Recent Exit';

export interface EmployeeRecord {
  Employee_ID: string;
  Record_Type: RecordType;
  Snapshot_Date: string;
  Department: string;
  Job_Role: string;
  Work_Location: string;
  Work_Arrangement: string;
  Shift_Pattern: string;
  Employment_Type: string;
  Hire_Date: string;
  Tenure_Months: number | null;
  Annual_Salary_CAD: number | null;
  Overtime_Hours_Last_30_Days: number | null;
  Workload_Score: number | null;
  Job_Satisfaction_Score: number | null;
  Work_Life_Balance_Score: number | null;
  Manager_Support_Score: number | null;
  Engagement_Score: number | null;
  Performance_Rating: number | null;
  Training_Hours_Last_90_Days: number | null;
  Absence_Days_Last_90_Days: number | null;
  Months_Since_Last_Promotion: number | null;
  Estimated_Replacement_Cost_CAD: number | null;
  Attrition_Within_90_Days: number | null;
  Exit_Date: string;
  Employment_Status: string;
}

export interface ParsedDataset {
  sourceName: string;
  loadedAt: string;
  referenceDate: string;
  allRows: EmployeeRecord[];
  historical: EmployeeRecord[];
  current: EmployeeRecord[];
  recentExits: EmployeeRecord[];
  eligible90Count: number;
  eligible60Count: number;
  eligible30Count: number;
  missingValueCount: number;
  warnings: string[];
  filterOptions: {
    departments: string[];
    jobRoles: string[];
    workLocations: string[];
    shiftPatterns: string[];
    workArrangements: string[];
    employmentTypes: string[];
  };
}

export interface DashboardFilters {
  department: string;
  jobRole: string;
  workLocation: string;
  shiftPattern: string;
}

export interface HorizonMetrics {
  horizonDays: 30 | 60 | 90;
  supported: boolean;
  unsupportedReason?: string;
  eligibleTotal: number;
  positiveTotal: number;
  baseRate: number;
  trainCount: number;
  testCount: number;
  trainDateRange: string;
  testDateRange: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
}

export interface FeatureDriver {
  featureKey: string;
  label: string;
  weight: number;
  direction: 'increases_risk' | 'reduces_risk';
}

export interface TrainedHorizonModel {
  horizonDays: 30 | 60 | 90;
  metrics: HorizonMetrics;
  weights: number[];
  bias: number;
  featureNames: string[];
  featureLabels: string[];
}

export interface PreprocessorState {
  numericFeatures: string[];
  categoricalFeatures: string[];
  numericMedians: Record<string, number>;
  numericMeans: Record<string, number>;
  numericStds: Record<string, number>;
  categoricalModes: Record<string, string>;
  categoricalVocab: Record<string, string[]>;
  featureNames: string[];
  featureLabels: string[];
}

export interface WorkforcePrediction {
  employee: EmployeeRecord;
  prob90: number;
  prob60: number | null;
  prob30: number | null;
  replacementCostCAD: number;
}

export interface ForecastSummary {
  horizonDays: 30 | 60 | 90;
  supported: boolean;
  unsupportedReason?: string;
  expectedDepartures: number;
  ciLow: number;
  ciHigh: number;
  expectedCostCAD: number;
  costCiLow: number;
  costCiHigh: number;
  workforceRate: number;
}

export interface MLBundle {
  trainedAt: string;
  preprocessor: PreprocessorState;
  model90: TrainedHorizonModel;
  model60: TrainedHorizonModel | null;
  model30: TrainedHorizonModel | null;
  metrics60: HorizonMetrics;
  metrics30: HorizonMetrics;
  topDrivers90: FeatureDriver[];
  currentPredictions: WorkforcePrediction[];
  representativeProfile: HypotheticalProfile;
  warnings: string[];
}

export interface WhatIfScenario {
  salaryIncreasePct: number;
  overtimeReductionPct: number;
  satisfactionDelta: number;
  workloadReduction: number;
  managerSupportDelta: number;
}

export interface HypotheticalProfile {
  Department: string;
  Job_Role: string;
  Work_Location: string;
  Work_Arrangement: string;
  Shift_Pattern: string;
  Employment_Type: string;
  Tenure_Months: number;
  Annual_Salary_CAD: number;
  Overtime_Hours_Last_30_Days: number;
  Workload_Score: number;
  Job_Satisfaction_Score: number;
  Work_Life_Balance_Score: number;
  Manager_Support_Score: number;
  Engagement_Score: number;
  Performance_Rating: number;
  Training_Hours_Last_90_Days: number;
  Absence_Days_Last_90_Days: number;
  Months_Since_Last_Promotion: number;
}

export interface ProfileContribution {
  featureKey: string;
  label: string;
  contribution: number;
  direction: 'risk' | 'retention';
}

export interface SimulationResult {
  prob90: number;
  prob60: number | null;
  prob30: number | null;
  retention90: number;
  retention60: number | null;
  retention30: number | null;
  riskBand: 'Low' | 'Moderate' | 'Elevated' | 'High';
  windowBreakdown: {
    label: string;
    probability: number;
    isModalWindow: boolean;
  }[];
  mostLikelyWindowLabel: string | null;
  consistencyNote: string | null;
  topFactors: ProfileContribution[];
  interventions: {
    title: string;
    rationale: string;
  }[];
}

export interface ExecutiveAISummary {
  headline: string;
  keyFindings: string[];
  recommendations: string[];
  caveat: string;
}

export interface SimulatorAIExplanation {
  summary: string;
  driverNarrative: string;
  actionPlan: string[];
  ethicalBoundary: string;
}
