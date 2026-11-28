from pathlib import Path

# Anchor all paths to the project root regardless of cwd
PROJECT_ROOT        = Path(__file__).resolve().parents[2]

# Directory Paths
data_dir            = PROJECT_ROOT / 'data'
raw_data_path       = data_dir / 'raw' / 'Building Permit.xlsb'
processed_data_path = data_dir / 'processed' / 'bu_permits.csv'
faiss_index_path    = data_dir / 'faiss_index'

figures_dir         = PROJECT_ROOT / 'figures'
results_dir         = PROJECT_ROOT / 'results'
models_dir          = PROJECT_ROOT / 'models'
shap_dir            = PROJECT_ROOT / 'results' / 'shap'
metrics_dir         = PROJECT_ROOT / 'results' / 'metrics'

# Project Constants
RANDOM_STATE  = 42
# 20% Test Set for final Evaluation
TEST_SIZE     = 0.20
# 15% Validation Set
VAL_SIZE      = 0.15  
TARGET_COL    = 'JOBVALUE'
PERMIT_TYPE   = 'BU'

# Cost Class Bins (equal-frequency, 5 classes)
COST_BINS     = [0, 2800, 10000, 32000, 112000, float('inf')]
COST_LABELS   = ['Very Low', 'Low', 'Medium', 'High', 'Very High']

# Numeric Features - Standardized
NUMERIC_FEATURES = [
    'LOG_SQFT',        # log1p(TOTALSQUAREFEET)
    'LOG_UNITS',       # log1p(DWELLINGUNITS)
    'SQFT_PER_UNIT',   # TOTALSQUAREFEET / DWELLINGUNITS
    'PERMIT_YEAR',
    'PERMIT_MONTH',
]

# Raw numeric columns — used in clean_data() for imputation before log compression in engineer_features()
RAW_NUMERIC = [
    'TOTALSQUAREFEET',
    'DWELLINGUNITS',
]

BINARY_FEATURES = [
    'ISSINGLEFAMILY',
    'ISMULTIFAMILY',
    'ISCOMMERCIAL',
    'NEWCONSTRUCTION',
    'REMODEL',
    'ADDITION',
    'EXPRESSPLANREVIEW',
]

CATEGORICAL_FEATURES = [
    'ACTIVITY',
    'ZIPCODE',
    'GISCOUNCILDISTRICT',
    'REVIEWTYPE',
    'STATUSDESCRIPTION',
    'OCCUPANCY',
]

# Text columns retained for RAG pipeline document chunking
RAG_TEXT_COLUMNS = [
    'ADDRESS',
    'PROJECTDESCRIPTION',
    'WORKDESCRIPTION',
]

# Columns to drop for Transformer model input
# Extracted Date features PERMIT_YEAR, PERMIT_MONTH from ISSUEDATE/CREATEDDATE and drop them
MODEL_DROP_COLUMNS = [
    'JOBID',
    'ISSUEDATE',
    'COMPLETEDDATE',
    'CONTRACTORNAME',
    'CONTRACTORADDRESS',
    'CONTRACTORPHONE',
    'EXTERNALFILENUM',
    'WORKCODEPRINTED',
    'PERMITTYPE2LETTER',
    'ADDRESSOBJECTID',
    'APPLICANTNAME',
    'EXPRESSPLANREVIEWFEE',
    'TRADELIST',
    'OWNERADDRESS',
    'OWNERNAME',
    'OWNERCODE',
    'NEWSQUAREFEET',
    'REMODELSQUAREFEET',
    'ISREVIEWAPPROVED',
    'DESCRIPTION',
    'WORKCODE',
    'NEWCONSTRUCTIONCOST',
    'REMODELCONSTRUCTIONCOST',
    'GISDISTRICT',
]