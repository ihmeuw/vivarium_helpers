"""Code used to load files for the CSU Alzheimer's project."""
from typing import Literal
from codetiming import Timer
import os
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
try:
    from vivarium.artifact import Artifact
except ImportError:
    # vivarium versions before the vivarium-suite migration
    from vivarium import Artifact
from ...utils import convert_to_categorical, print_memory_usage

# Project directory
PROJECT_DIRECTORY = Path('/mnt/team/simulation_science/pub/models/vivarium_csu_alzheimers/')
# Artifact for models 10.0 - 12.2
FINAL_ARTIFACT_MODEL_NUMBER = '10.0'

LOCATIONS = [
    'United States of America',
    'Brazil',
    'China',
    'Germany',
    'Israel',
    'Japan',
    'Spain',
    'Sweden',
    'Taiwan',
    'United Kingdom',
]

# Model 14.0 scenarios. Each testing speed has a scenario with zero impact
# treatment and a scenario with treatment. In the zero impact scenarios,
# simulants are treated, but the treatment has no effect.
TESTING_SPEEDS = ['slow', 'intermediate', 'accelerated']
ZERO_IMPACT_SCENARIOS = [
    f'{speed}_testing_zero_impact_treatment' for speed in TESTING_SPEEDS]
WITH_TREATMENT_SCENARIOS = [
    f'{speed}_testing_with_treatment' for speed in TESTING_SPEEDS]
SCENARIOS = ['baseline'] + ZERO_IMPACT_SCENARIOS + WITH_TREATMENT_SCENARIOS
# Display names for the final results. The zero impact treatment scenarios
# are shown as 'No Treatment'. These match the scenario names in the MSLT
# output, so the inverse map converts MSLT scenarios to sim names.
SCENARIO_NAME_MAP = {'baseline': 'Reference'} | {
    f'{speed}_testing_{treatment}': f'{speed.title()} Testing, {display_name}'
    for speed in TESTING_SPEEDS
    for treatment, display_name in [
        ('zero_impact_treatment', 'No Treatment'),
        ('with_treatment', 'With Treatment'),
    ]
}

# TODO: Maybe move these somewhere that makes more sense
# NOTE: Prior to model 12, these included age group '60_to_64' as well
TESTING_ELIGIBLE_AGE_GROUPS = [
    '65_to_69', '70_to_74', '75_to_79']
TREATMENT_ELIGIBLE_AGE_GROUPS = [
    '65_to_69', '70_to_74', '75_to_79', '80_to_84']

# Parquet filters in disjunctive normal form to use when loading data
# for final results, to save memory and time
FINAL_RESULTS_FILTERS = {
    # Keep all deaths, due to both 'alzheimers_disease_state' and
    # 'other_causes'
    'deaths': None,
    # Filter out 'other_causes' YLLs
    'ylls': [('entity', '==', 'alzheimers_disease_state')],
    # Filter out 'treatment' and 'all_causes' YLDs - treatment should
    # have all 0s for YLDs, and all-causes YLDs are eaual to YLDs due to
    # AD
    'ylds': [('entity', '==', 'alzheimers_disease_and_other_dementias')],
    # No filters for AD prevalence
    'person_time_alzheimers_disease_and_other_dementias': None,
    # No filters for new simulant counts (BBBM incidence)
    'counts_new_simulants': None,
    # No filters for AD transition counts (MCI and AD incidence)
    'transition_count_alzheimers_disease_and_other_dementias': None,
    # Filter out 'not_tested' (unneeded and all 0.0 anyway)
    'counts_bbbm_tests': [
        ('bbbm_test_results', '!=', 'not_tested'),
        ('age_group', 'in', TESTING_ELIGIBLE_AGE_GROUPS),
        # Filter out baseline scenario since it's all 0s
        ('scenario', '!=', 'baseline'),
    ],
    # Filter out 'not_tested' and 'bbbm' among those eligible for CSF/PET
    'counts_baseline_tests_among_eligible': [('testing_state', 'in', ['csf', 'pet'])],
    # Filter to the transitions relevant to the measures we care about
    'transition_count_treatment': [
        ('sub_entity', 'in',
         [
             # Old treatment state names, pre-2026
             'waiting_for_treatment_to_full_effect_long',
             'waiting_for_treatment_to_full_effect_short',
             # New treatment state name after Jan/Feb 2026 updates
             # NOTE:
             # We're not actually using this dataframe to count
             # treatments anymore, but adding this state prevents errors
             # from loading an empty dataframe
             'waiting_for_treatment_to_treatment_effect',
          ]
        ),
        ('age_group', 'in', TREATMENT_ELIGIBLE_AGE_GROUPS),
        # Filter to the with treatment scenarios. Baseline is all 0s, and
        # the zero impact scenarios get 0s in the final results.
        ('scenario', 'in', WITH_TREATMENT_SCENARIOS),
    ],
    # Filter out 0 treatment months, and to testing-eligible age groups
    'treatment_duration': [
        ('sub_entity', '!=', 0),
        ('age_group', 'in', TESTING_ELIGIBLE_AGE_GROUPS),
        # Filter to the with treatment scenarios. Baseline is all 0s, and
        # the zero impact scenarios get 0s in the final results.
        ('scenario', 'in', WITH_TREATMENT_SCENARIOS),
    ],
}

def get_query_strings_from_parquet_filters(parquet_filters):
    """Generate pandas DataFrame query strings from the filter
    specifications used for loading parquet files. These will be used to
    filter the dataframes when processing in case they were loaded
    without filtering.

    Args:
        parquet_filters (dict): A dictionary where keys are file names
            and values are either None or lists of filter
            specifications. Each filter specification is a tuple of the
            form (column_name, operator, value).
    Returns:
        dict: A dictionary where keys are file names and values are
            query strings that can be used with pandas
            DataFrame.query(), or None if the list of filters for the
            file was None.
    """
    queries = {}
    for filename, filters in parquet_filters.items():
        # print(filters)
        if filters is None:
            query_string = None
        else:
            # Must explicitly convert tuple elements to strings using
            # repr before joining because lists and numbers need to be
            # converted to strings, and strings need repr to keep their
            # quotes in the final query string. filters = list of tuples
            # of the form (column, op, value), where value is genrally a
            # string, number, or list.
            query_substrings = [
                ' '.join((column, op, repr(value)))
                for column, op, value in filters]
            # Parenthesize each subquery before joining with 'and'
            query_string = ' and '.join(f'({s})' for s in query_substrings)
        queries[filename] = query_string

    return queries

# Generate pandas query strings equivalent to the parquet filters above
FINAL_RESULTS_FILTER_QUERIES = get_query_strings_from_parquet_filters(
    FINAL_RESULTS_FILTERS)

def list_paths(directory):
    """List paths of all entries in a directory."""
    with os.scandir(directory) as entries:
        paths = [entry.path for entry in entries]
    return paths

def list_batch_run_directories(model_run_dir):
    """List directories of all batch runs for a given model run."""
    if 'model12.2' in str(model_run_dir):
        # Model 12.2 had two extra levels of subdirectories for each
        # batch run.  We need to loop through those to get the run
        # directories.
        batch_run_dirs = []
        for batch_dir in list_paths(model_run_dir): # batch{n}
            model_spec_dir = Path(batch_dir) / 'model_spec'
            run_dirs = list_paths(model_spec_dir) # timestamp directory
            assert len(run_dirs) == 1, \
                f"wrong number of run directories: {run_dirs}"
            batch_run_dirs.append(str(model_spec_dir / run_dirs[0]))
    else:
        # For other models (8.4, 8.7), timestamp directories are
        # directly under the model run directory
        batch_run_dirs = list_paths(model_run_dir)
    return batch_run_dirs

def get_results_directory(run_directory):
    """Get the path to the results subdirectory of a model run directory."""
    run_directory = Path(run_directory)
    if run_directory.name == '2025_10_29_20_41_39':
        # One batch had to be deduplicated
        results_directory = run_directory / 'deduplicated_results'
    else:
        results_directory = run_directory / 'results'
    return results_directory

# def get_location_results_dict(
#         results_dirs: list|str|Path, locations: list|None = None):
#     """Get a dictionary mapping a location name to the results directory
#     for that location's simulation run. If the results from all
#     locations have been concatenated and stored in a single directory
#     passed to `results_dirs`,
#     this will return {'all': results_dirs}.
#     """
#     match results_dirs, locations:
#         case str() | Path(), None:
#             # Option 1: All locations concatenated in one results
#             # directory
#             location_to_results_dir = {'all': results_dirs}
#         case list(), list():
#             # Option 2: One results directory per location
#             location_to_results_dir = {
#                 loc: path for loc, path in zip(locations, results_dirs)}
#         case _:
#             raise ValueError(
#                 "Must either pass a single directory and None for locations"
#                 ", or a list of directories and a list of locations")
#     return location_to_results_dir

def get_location_results_dict(
        run_dirs: list, locations: list|Literal['all']='all'):
    """Get a dictionary mapping a location name to the results directory
    for that location's simulation run. If the results from all
    locations have been concatenated and stored in a single directory
    passed to `results_dirs`,
    this will return {'all': results_dirs}.
    """
    if locations=='all':
        locations = [locations]
    location_to_results_dir = {
        loc: get_results_directory(path)
        for loc, path in zip(locations, run_dirs)}
    return location_to_results_dir

def get_location_artifact_dict(
        locations, artifact_model_number, project_dir=PROJECT_DIRECTORY):
    """Get a dictionary mapping a location name to its artifact path. """
    project_dir = Path(project_dir)
    location_to_artifact_subdir = {
        loc: loc.lower().replace(' ', '_') for loc in locations}
    artifact_subpaths = [
        f'artifacts/model{artifact_model_number}/' + subdir + '.hdf'
        for subdir in location_to_artifact_subdir.values()]

    location_to_artifact_path = {
        # Make sure artifact directory is stored as a string, not a Path
        # object, since it'll be stored as a string in the simulation
        # output, and we'll need to reverse this dict to map from
        # directories to locations
        loc: str(project_dir / subpath) for loc, subpath
        in zip(locations, artifact_subpaths)}

    return location_to_artifact_path

def get_column_dtypes(locations):
    """Create a dictionary mapping column names to datatypes. We specify
    integer dtypes and ordered Categoricals to convert years from
    strings to ints, save memory, and have a standardized ordering of
    column entries.
    """
    # Order locations lexicographically
    location_dtype = pd.CategoricalDtype(sorted(locations), ordered=True)

    # int16 ranges from -32768 to 32767 (I think), which is sufficient to
    # represent all years 2025-2100. uint8 only goes from 0 to 255, which is
    # too small.
    year_dtype = 'int16'

    # Store draws as ints instead of categoricals since we'll be
    # concatenating different draws from different results directories
    input_draw_dtype = 'int16'

    # Order sexes alphabetically
    sex_dtype = pd.CategoricalDtype(['Female', 'Male'], ordered=True)

    # Order age groups chronologically
    age_groups = [f'{age}_to_{age + 4}' for age in range(25, 95, 5)] + ['95_plus']
    age_group_dtype = pd.CategoricalDtype(age_groups, ordered=True)

    # Order scenarios by complexity
    scenario_dtype = pd.CategoricalDtype(SCENARIOS, ordered=True)

    # Map column names to dtypes
    colname_to_dtype = {
        'location': location_dtype,
        'event_year': year_dtype,
        'age_group': age_group_dtype,
        'sex': sex_dtype,
        'scenario': scenario_dtype,
        'input_draw': input_draw_dtype,
    }
    return colname_to_dtype

def get_age_map(
        artifact_path,
        # Filter to ages that actually appear in our sim by default
        filter_terms=["age_start >= 25"],
        # Convert age_group to categorical by default
        age_group_dtype='category',
    ):
    """Load age_bins from the specified artifact, and add an age_group
    column with age groups that match simulation output. Optionally
    filter to certain age groups and specify the dtype of the added
    age_group column.
    """
    art = Artifact(artifact_path, filter_terms)
    # age_bins is an empty DataFrame with a MultiIndex storing age group data
    age_bins = art.load('population.age_bins')
    age_map = (
        age_bins
        .reset_index()
        .assign(
            age_group=lambda df: df['age_group_name'].str.replace(' ', '_'))
        .pipe(lambda df: df.astype({'age_group': age_group_dtype})
              if age_group_dtype is not None else df)
    )
    return age_map

# For testing: Run directory containing model 8.3 results for all
# locations
model_run_subdir = 'results/abie_consistent_model_test/united_states_of_america/2025_10_28_08_55_05/'

# Results directory for model 8.3, for testing
results_dirs = [get_results_directory(PROJECT_DIRECTORY / model_run_subdir)]

#### Generate global dictionaries to use as defaults for loading data ####

# Create location-to-directory dictionaries
location_to_results_dir = get_location_results_dict(results_dirs)

location_to_artifact_path = get_location_artifact_dict(
    LOCATIONS, FINAL_ARTIFACT_MODEL_NUMBER)

# Create column-to-datatype dictionary
colname_to_dtype = get_column_dtypes(LOCATIONS)

#### Functions to load data ####

def load_artifact_data(
    key,
    filter_terms=None,
    location_to_artifact_path=location_to_artifact_path,
):
    dfs = {} # dict to map locations to artifact data
    for location, path in location_to_artifact_path.items():
        art = Artifact(path, filter_terms)
        # Check to make sure location matches artifact
        art_locations = art.load('metadata.locations')
        assert len(art_locations) == 1 and art_locations[0] == location, \
            f'Unexpected locations in artifact: {location=}, {art_locations=}'
        df = art.load(key)
        dfs[location] = df
    if all('location' in df.index.names for df in dfs.values()):
        data = pd.concat(dfs.values())
    else:
        data = pd.concat(dfs, names=['location', *df.index.names])
    return data

def load_sim_output(
        measure,
        results_dict=location_to_results_dir,
        # Pass None to skip filtering locations (when None, must also
        # pass assign_location=False or raw=True)
        location_to_artifact_path=location_to_artifact_path,
        # specify dtypes of certain columns
        colname_to_dtype=colname_to_dtype,
        drop_superfluous_cols=True, # drop redundant or empty columns
        # Sets the 'read_dictionary' key of kwargs, which is passed to
        # pyarrow.parquet.read_table()
        force_parquet_dictionaries=True,
        force_pandas_categoricals=True,
        aggregate_seeds=True,
        assign_location=True,
        raw=False, # Overrides other parameters if True
        **kwargs, # keyword args to pass to .read_parquet
    ):
    """Load simulation output from .parquet files for all locations,
    optionally reducing the size of the data when possible. Returns
    concatenated outputs with a 'location' column added.
    """
    # Override optional transformations if raw=True
    if raw:
        drop_superfluous_cols = False
        force_parquet_dictionaries = False
        force_pandas_categoricals = False
        aggregate_seeds = False
        assign_location = False

    # Determine whether results for all locations are stored in same
    # directory, or if different locations have different results
    # directories
    match location_to_results_dir:
        case {'all': _}:
            all_locations_together = True
        case _:
            all_locations_together = False

    if all_locations_together and assign_location and location_to_artifact_path is None:
        raise ValueError(
            "Must provide mapping of artifacts to locations  when" \
            " assign_location=True and all locations are concatenated" \
            " in the simulation outputs."
        )

    dfs = []
    for location, directory in results_dict.items():

        # NOTE: New Vivarium version stores each measure in a folder
        # instead of a single .parquet file
        parquet_file_path = Path(directory) / measure #f'{measure}.parquet'
        # The ParquetDataset object has a .schema attribute we can use
        # to get its column names and data types
        parquet_dataset = pa.parquet.ParquetDataset(parquet_file_path)
        # # NOTE: This code no longer works with datasets stored in
        # # directories instead of single parquet files:
        # # Read the Parquet file's schema to get column names and data types
        # parquet_schema = pq.read_schema(parquet_file_path)

        if (
            all_locations_together
            and location_to_artifact_path is not None
        ):
            if 'artifact_path' in parquet_dataset.schema.names:
                # Filter to locations in list
                location_filter = (
                    'artifact_path',
                    'in',
                    list(location_to_artifact_path.values()),
                )
                user_filters = kwargs.get('filters') # Defaults to None
                kwargs['filters'] = add_parquet_AND_filter(
                    location_filter, user_filters)
                # TODO: Use logging not printing
                # print(location_filter)
            else:
                print("'artifact_path' column missing from parquet file."
                      " Not filtering locations.")

        if force_parquet_dictionaries:
            # Read all columns as dictionaries except those containing
            # floating point values
            kwargs['read_dictionary'] = [
                col.name for col in parquet_dataset.schema
                if not pa.types.is_floating(col.type)]

        # TODO: Use logging not printing
        # print(kwargs.get('filters'))
        # Read the parquet file
        df = pd.read_parquet(parquet_file_path, **kwargs)
        # df = parquet_dataset.read(**kwargs).to_pandas()
        print_memory_usage(df, 'after read_parquet')

        if drop_superfluous_cols:
            # Drop redundant columns
            for col1, col2 in [
                ('input_draw', 'input_draw_number'),
                ('entity', 'sub_entity'),
            ]:
                if (col1 in df and col2 in df and df[col1].equals(df[col2])):
                    df.drop(columns=col2, inplace=True)
            # Drop empty columns (e.g., sub-entity)
            for col in df:
                if df[col].isna().all():
                    df.drop(columns=col, inplace=True)
        if colname_to_dtype is not None:
            df = df.astype(
                # Filter to avoid KeyError
                {c: dtype for c, dtype
                 in colname_to_dtype.items() if c in df},
                 # NOTE: If copy-on-write is enabled, copy keyword is
                 # ignored
                 copy=False)
        if force_pandas_categoricals:
            convert_to_categorical(
                df, exclude_cols=colname_to_dtype or (), inplace=True)
        if aggregate_seeds:
            # Group sum values across random seeds
            groupby_cols = df.columns.difference(
                ['random_seed', 'value']).to_list()
            # Use observed=False to handle Categoricals; use
            # dropna=False in case sub_entity or some other column has
            # NaNs
            df = df.groupby(
                groupby_cols, observed=True,
                as_index=False, dropna=False)['value'].sum()
        if assign_location:
            if all_locations_together:
                # NOTE: location_to_artifact_path is guaranteed not to
                # be None because assign_location and
                # all_locations_together are both True

                # Find or create a Categorical dtype with all locations
                location_dtype = colname_to_dtype.get(
                    'location',
                    pd.CategoricalDtype(
                        sorted(location_to_artifact_path.keys()), ordered=True)
                )
                # Invert the dictionary so we can map artifact paths to
                # locations
                artifact_path_to_location = {
                    path: loc for loc, path
                    in location_to_artifact_path.items()}
                if 'artifact_path' in df:
                    df['location'] = df['artifact_path'].map(
                        artifact_path_to_location).astype(location_dtype)
                else:
                    # In case the engineers change the DataFrame format
                    # on us...
                    print("'artifact_path' column missing from DataFrame."
                          " Not assigning locations.")
            else:
                # NOTE: location_to_results_dir contains actual
                # locations as keys (not 'all') since
                # all_locations_together is False

                # Find or create a Categorical dtype with all locations
                # to avoid converting back to object dtype.
                location_dtype = colname_to_dtype.get(
                    'location',
                    pd.CategoricalDtype(
                        sorted(location_to_results_dir.keys()), ordered=True)
                )
                df['location'] = location
                df['location'] = df['location'].astype(location_dtype)
        dfs.append(df)
    # TODO: Maybe if assign_location is False and all_locations_together
    # is also False (and there is more than one location?), we should
    # return a dict mapping locations to dataframes (or just a list of
    # dataframes?) instead of concatenating, since it won't be possible
    # to filter the resulting concatenated dataframe by location...
    df = pd.concat(dfs, ignore_index=True)
    return df

@Timer(name="BatchLoadingTimer", initial_text=True)
def load_measure_from_batch_runs(
        measure,
        batch_run_dirs,
        locations=LOCATIONS,
        # With n = 1 this loads all 10 locations at once, which may use
        # too much memory. With n > 1, this loads the locations in n
        # groups of approximate size 10 / n before aggregating seeds,
        # which is slightly slower but uses less memory.
        n_location_groups=1,
        filter_burn_in_years=True,
        filter_youngest_age_group=True,
        artifact_model_number=FINAL_ARTIFACT_MODEL_NUMBER,
        colname_to_dtype=colname_to_dtype,
        project_dir=PROJECT_DIRECTORY,
        **kwargs
    ):
    """Load data from multiple batch runs, aggregate random seeds, and
    concatenate.
    """
    # aggregate seeds by default, and warn if False was passed
    if not kwargs.setdefault('aggregate_seeds', True):
        # Documentation for setdefault: If key is in the dictionary,
        # return its value. If not, insert key with a value of default
        # and return default.
        print("Warning: Not aggregating seeds, which may require lots of memory")
    additional_filters = []
    if filter_burn_in_years:
        # Filter out years before 2025 because for model 8.4, years
        # 2022-2024 are for burn-in
        additional_filters.append(('event_year', '>=', '2025'))
    if filter_youngest_age_group:
        # Filter out age group 25-29 because it has 0s for all measures
        # after we updated the model in Jan/Feb 2026
        additional_filters.append(('age_group', '!=', '25_to_29'))
    for f in additional_filters:
        # Add the new filter to the user filters
        kwargs['filters'] = add_parquet_AND_filter(f, kwargs.get('filters'))
    dfs = []
    print(kwargs.get('filters'))
    for run_dir in batch_run_dirs:
        # All locations (in any location subgroup) are stored in the
        # same output file, so we pass 'all'
        location_to_results_dir = get_location_results_dict([run_dir], 'all')
        print(location_to_results_dir)
        for i in range(n_location_groups):
            # Group locations into n groups. This seems to work for any
            # n and splits as evenly as possible, front-loading with
            # larger groups at the beginning.
            location_group = locations[i::n_location_groups]
            # print(location_group)
            location_to_artifact_path = get_location_artifact_dict(
                location_group, artifact_model_number, project_dir
            )
            # location_to_results_dir, location_to_artifact_path = get_results_and_artifact_dicts(
            #     location_group, run_dir, artifact_model_number, project_dir
            # )
            # print(location_to_artifact_path)
            df = load_sim_output(
                measure, location_to_results_dir, location_to_artifact_path, colname_to_dtype, **kwargs
            )
            print_memory_usage(df, 'after aggregating seeds and converting dtypes')
            dfs.append(df)
    measure_df = pd.concat(dfs, ignore_index=True)
    print_memory_usage(measure_df, 'total')
    measure_df = measure_df.astype(colname_to_dtype)
    print_memory_usage(measure_df, 'after enforcing dtypes')
    return measure_df

def add_parquet_AND_filter(new_filter, existing_filters):
    """Add a filter to an existing list of parquet filters in
    disjunctive normal form (DNF). The new filter will be combined with
    the ALL existing filters via conjunction (AND), so adding the new
    filter will result in a stricter filtering criterion.
    """
    match existing_filters:
        case None:
            # No existing filters -- create a single AND group
            filters = [new_filter]
        case list([tuple((_, _, _)), *_]):
            # Existing filters consist of one AND group -- add the new filter
            filters = [new_filter, *existing_filters]
        case list([list([tuple((_, _, _)), *_]), *_]):
            # Add the filter to each AND group in the outer OR group
            filters = [[new_filter, *and_group] for and_group in existing_filters]
        case _:
            raise ValueError(f"Malformed parquet filter: {existing_filters}")
    return filters
