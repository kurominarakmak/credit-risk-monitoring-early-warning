"""Freddie Mac SFLLD Release 48 sample file layout.

The official files have no header row. These ordered names were checked against
Freddie Mac's published file_layout.xlsx and against the downloaded samples.
"""

ORIGINATION_COLUMNS = [
    "Classic FICO®",
    "First Payment Date",
    "First Time Homebuyer Indicator",
    "Maturity Date",
    "Metropolitan Statistical Area (MSA) Or Metropolitan Division",
    "Mortgage Insurance Percentage (MI %)",
    "Number of Units",
    "Occupancy Status",
    "Original Combined Loan-to-Value (CLTV)",
    "Original Debt-to-Income (DTI) Ratio",
    "Original UPB",
    "Original Loan-to-Value (LTV)",
    "Original Interest Rate",
    "Channel",
    "Prepayment Penalty Indicator",
    "Amortization Type",
    "Property State",
    "Property Type",
    "Postal Code",
    "Loan Identifier",
    "Loan Purpose",
    "Original Loan Term",
    "Number of Borrowers",
    "Seller Name",
    "Super Conforming Flag",
    "Pre-HARP Loan Sequence Number",
    "Special Eligibility Program",
    "HARP Indicator",
    "Property Valuation Method",
    "Interest Only (I/O) Indicator",
    "VantageScore® 4.0",
]

PERFORMANCE_COLUMNS = [
    "Loan Identifier",
    "Period",
    "Current Actual UPB",
    "Current Loan Delinquency Status",
    "Loan Age",
    "Remaining Months to Legal Maturity",
    "Underwriting Defect and Major Servicing Defect Settlement Date",
    "Modification Flag",
    "Zero Balance Code",
    "Zero Balance Effective Date",
    "Current Interest Rate",
    "Current Non-Interest Bearing UPB",
    "Due Date of Last Paid Installment (DDLPI)",
    "MI Recoveries",
    "Net Sales Proceeds",
    "Non MI Recoveries",
    "Total Expenses",
    "Legal Costs",
    "Maintenance and Preservation Costs",
    "Taxes and Insurance",
    "Miscellaneous Expenses",
    "Actual Loss",
    "Cumulative Modification Costs",
    "Interest Rate Step Indicator",
    "Payment Deferral Flag",
    "Estimated Loan-to-Value (ELTV)",
    "Zero Balance Removal UPB",
    "Delinquent Accrued Interest",
    "Delinquency Due to Disaster",
    "Borrower Assistance Plan",
    "Current Period Modification Costs",
    "Current Interest Bearing UPB",
    "Mortgage Insurance Cancellation Indicator",
    "Servicer Name",
    "Bankruptcy Cramdown Costs",
]

ORIGINATION_LAYOUT_URL = "https://www.freddiemac.com/fmac-resources/research/pdf/file_layout.xlsx"
USER_GUIDE_URL = "https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf"
RELEASE_LABEL = "R48-S"

EXPECTED_ORIGINATION_FIELDS = 31
EXPECTED_PERFORMANCE_FIELDS = 35

FEATURE_NUMERIC = [
    "fico_at_origination",
    "original_dti",
    "original_cltv",
    "original_ltv",
    "original_upb",
    "original_rate",
    "original_term_months",
    "mortgage_insurance_pct",
    "number_of_units",
    "number_of_borrowers",
    "current_upb",
    "loan_age_months",
    "remaining_months",
    "current_rate",
    "delinq_bucket",
    "max_delinq_bucket_prev_6m",
    "months_30plus_prev_6m",
]

FEATURE_CATEGORICAL = [
    "first_time_homebuyer",
    "occupancy_status",
    "channel",
    "amortization_type",
    "property_state",
    "property_type",
    "loan_purpose",
    "interest_only_flag",
    "borrower_assistance_plan",
    "disaster_delinquency_flag",
]

MACRO_FEATURE_NUMERIC = [
    "unemployment_latest",
    "unemployment_change_12m",
]

TARGET_COLUMN = "severe_delinquency_12m"
