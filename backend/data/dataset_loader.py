from __future__ import annotations

import csv
import io
import math
import re
import warnings
import zipfile
from array import array
from dataclasses import dataclass
from pathlib import Path

import torch


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "AeroTwin_Synthetic_PINN_Dataset.zip"
)

SYNTHETIC_UNITS = {
    "x_m": "m",
    "y_m": "m",
    "t_s": "s",
    "temperature_K": "K",
    "measurement_std_K": "K",
}

_THERMAL_DOMAIN = {
    "x_m": (0.0, 0.1),
    "y_m": (0.0, 0.06),
    "t_s": (0.0, 10.0),
    "temperature_K": (0.0, None),
}


class DatasetWarning(UserWarning):
    """A dataset row was skipped during input validation."""


@dataclass(frozen=True)
class RawDatasetFile:
    """Point data and original variable metadata from one Tecplot ASCII file."""

    values: torch.Tensor
    variables: tuple[str, ...]
    units: dict[str, str | None]
    expected_rows: int
    invalid_rows: int
    missing_rows: int

    @property
    def rows_loaded(self) -> int:
        return self.values.shape[0]

    @property
    def rows_skipped(self) -> int:
        return self.invalid_rows + self.missing_rows


def _read_csv_from_zip(zip_file, filename):
    """Read CSV headers and rows from a dataset ZIP archive."""
    try:
        with zip_file.open(filename) as binary_file:
            with io.TextIOWrapper(
                binary_file,
                encoding="utf-8-sig",
                newline="",
            ) as text_file:
                reader = csv.DictReader(text_file)
                if not reader.fieldnames:
                    raise ValueError(f"{filename} is empty or has no header.")
                fieldnames = reader.fieldnames
                rows = list(reader)
    except UnicodeDecodeError as exc:
        raise ValueError(f"{filename} is not valid UTF-8 CSV data.") from exc
    except csv.Error as exc:
        raise ValueError(f"Could not parse {filename}: {exc}") from exc

    if len(fieldnames) != len(set(fieldnames)):
        raise ValueError(f"{filename} contains duplicate column names.")
    return fieldnames, rows


def _validate_headers(filename, fieldnames, required_columns):
    missing_columns = [
        column for column in required_columns if column not in fieldnames
    ]
    if missing_columns:
        missing = ", ".join(missing_columns)
        raise ValueError(f"{filename} is missing required columns: {missing}.")


def _clean_numeric_rows(rows, columns, source, bounds=None):
    """Convert numeric fields and skip incomplete, invalid, or out-of-range rows."""
    valid_rows = []
    invalid_line_numbers = []

    for line_number, row in enumerate(rows, start=2):
        parsed_values = {}
        try:
            if None in row:
                raise ValueError("unexpected extra fields")

            for column in columns:
                raw_value = row.get(column)
                if raw_value is None or not raw_value.strip():
                    raise ValueError(f"missing {column}")

                value = float(raw_value)
                if not math.isfinite(value):
                    raise ValueError(f"non-finite {column}")

                if bounds and column in bounds:
                    minimum, maximum = bounds[column]
                    if minimum is not None and value < minimum:
                        raise ValueError(f"{column} is below its valid range")
                    if maximum is not None and value > maximum:
                        raise ValueError(f"{column} is above its valid range")

                if column == "measurement_std_K" and value <= 0:
                    raise ValueError("measurement_std_K must be positive")

                parsed_values[column] = value
        except (TypeError, ValueError, OverflowError):
            invalid_line_numbers.append(line_number)
            continue

        valid_row = dict(row)
        valid_row.update(parsed_values)
        valid_rows.append(valid_row)

    if invalid_line_numbers:
        preview = ", ".join(str(number) for number in invalid_line_numbers[:5])
        suffix = "..." if len(invalid_line_numbers) > 5 else ""
        warnings.warn(
            f"Skipped {len(invalid_line_numbers)} invalid row(s) in {source} "
            f"at CSV line(s) {preview}{suffix}.",
            DatasetWarning,
            stacklevel=2,
        )

    return valid_rows


def _load_csv_table(zip_file, filename, required_columns, numeric_columns):
    fieldnames, rows = _read_csv_from_zip(zip_file, filename)
    _validate_headers(filename, fieldnames, required_columns)
    return _clean_numeric_rows(
        rows,
        numeric_columns,
        filename,
        bounds=_THERMAL_DOMAIN,
    )


def _to_tensor(rows, columns, device):
    """Convert selected CSV columns into a float32 tensor."""
    if not rows:
        return torch.empty((0, len(columns)), dtype=torch.float32, device=device)

    values = [
        [float(row[column]) for column in columns]
        for row in rows
    ]

    if not all(math.isfinite(value) for row in values for value in row):
        raise ValueError("Refusing to create a tensor containing non-finite data.")

    return torch.tensor(
        values,
        dtype=torch.float32,
        device=device,
    )


def _require_rows(rows, source):
    if not rows:
        raise ValueError(f"{source} contains no valid data rows.")


def _split_reference_rows(rows, source):
    splits = {"train": [], "test": []}
    invalid_line_numbers = []

    for line_number, row in enumerate(rows, start=2):
        split = row.get("split")
        normalized_split = split.strip().lower() if split else ""
        if normalized_split not in splits:
            invalid_line_numbers.append(line_number)
            continue
        splits[normalized_split].append(row)

    if invalid_line_numbers:
        preview = ", ".join(str(number) for number in invalid_line_numbers[:5])
        suffix = "..." if len(invalid_line_numbers) > 5 else ""
        warnings.warn(
            f"Skipped {len(invalid_line_numbers)} row(s) with an invalid split "
            f"in {source} at CSV line(s) {preview}{suffix}.",
            DatasetWarning,
            stacklevel=2,
        )

    return splits["train"], splits["test"]


def load_dataset(zip_path=None, device: str | torch.device = "cpu"):
    """
    Load the synthetic 2D transient heat dataset used by the PINN trainer.

    Coordinates are in metres, time is in seconds, and temperatures are in
    kelvin. Incomplete, non-numeric, non-finite, or out-of-domain rows are
    skipped with a DatasetWarning. This model-specific loader does not load the
    experimental Tecplot archives; use load_raw_dataset for those files.
    """
    if zip_path is None:
        zip_path = DEFAULT_DATASET_PATH

    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Dataset ZIP file not found: {zip_path}")

    required_files = {
        "sensor_data.csv": (
            ["sensor_id", "x_m", "y_m", "t_s", "temperature_K", "measurement_std_K"],
            ["x_m", "y_m", "t_s", "temperature_K", "measurement_std_K"],
        ),
        "boundary_conditions.csv": (
            ["x_m", "y_m", "t_s", "temperature_K"],
            ["x_m", "y_m", "t_s", "temperature_K"],
        ),
        "reference_temperature_field.csv": (
            ["x_m", "y_m", "t_s", "temperature_K", "split"],
            ["x_m", "y_m", "t_s", "temperature_K"],
        ),
        "collocation_points.csv": (
            ["x_m", "y_m", "t_s"],
            ["x_m", "y_m", "t_s"],
        ),
        "initial_conditions.csv": (
            ["x_m", "y_m", "t_s", "temperature_K"],
            ["x_m", "y_m", "t_s", "temperature_K"],
        ),
    }

    try:
        with zipfile.ZipFile(zip_path, "r") as zip_file:
            available_files = set(zip_file.namelist())
            for filename in required_files:
                if filename not in available_files:
                    raise FileNotFoundError(
                        f"Missing {filename} inside dataset ZIP."
                    )

            tables = {
                filename: _load_csv_table(
                    zip_file,
                    filename,
                    required_columns,
                    numeric_columns,
                )
                for filename, (required_columns, numeric_columns)
                in required_files.items()
            }
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid dataset ZIP archive: {zip_path}") from exc

    sensor_rows = tables["sensor_data.csv"]
    boundary_rows = tables["boundary_conditions.csv"]
    reference_rows = tables["reference_temperature_field.csv"]
    collocation_rows = tables["collocation_points.csv"]
    initial_rows = tables["initial_conditions.csv"]

    for rows, source in (
        (sensor_rows, "sensor_data.csv"),
        (boundary_rows, "boundary_conditions.csv"),
        (collocation_rows, "collocation_points.csv"),
        (initial_rows, "initial_conditions.csv"),
    ):
        _require_rows(rows, source)

    reference_train_rows, reference_test_rows = _split_reference_rows(
        reference_rows,
        "reference_temperature_field.csv",
    )
    _require_rows(reference_train_rows, "reference_temperature_field.csv train split")
    _require_rows(reference_test_rows, "reference_temperature_field.csv test split")

    return {
        "sensor_points": _to_tensor(
            sensor_rows, ["x_m", "y_m", "t_s"], device
        ),
        "sensor_temperature": _to_tensor(
            sensor_rows, ["temperature_K"], device
        ),
        "sensor_std": _to_tensor(
            sensor_rows, ["measurement_std_K"], device
        ),
        "boundary_points": _to_tensor(
            boundary_rows, ["x_m", "y_m", "t_s"], device
        ),
        "boundary_temperature": _to_tensor(
            boundary_rows, ["temperature_K"], device
        ),
        "collocation_points": _to_tensor(
            collocation_rows, ["x_m", "y_m", "t_s"], device
        ),
        "initial_points": _to_tensor(
            initial_rows, ["x_m", "y_m", "t_s"], device
        ),
        "initial_temperature": _to_tensor(
            initial_rows, ["temperature_K"], device
        ),
        "reference_train_points": _to_tensor(
            reference_train_rows, ["x_m", "y_m", "t_s"], device
        ),
        "reference_train_temperature": _to_tensor(
            reference_train_rows, ["temperature_K"], device
        ),
        "reference_test_points": _to_tensor(
            reference_test_rows, ["x_m", "y_m", "t_s"], device
        ),
        "reference_test_temperature": _to_tensor(
            reference_test_rows, ["temperature_K"], device
        ),
        "units": dict(SYNTHETIC_UNITS),
    }


def _parse_tecplot_header(header_lines, source):
    header = "".join(header_lines)
    variables_match = re.search(r"\bVARIABLES\s*=", header, re.IGNORECASE)
    if not variables_match:
        raise ValueError(f"{source} has no Tecplot VARIABLES declaration.")

    variable_section = header[variables_match.end():]
    zone_match = re.search(r"\bZONE\b", variable_section, re.IGNORECASE)
    if not zone_match:
        raise ValueError(f"{source} has no Tecplot ZONE declaration.")

    variable_text = variable_section[:zone_match.start()]
    variable_rows = csv.reader(io.StringIO(variable_text), skipinitialspace=True)
    variables = tuple(
        value.strip()
        for row in variable_rows
        for value in row
        if value.strip()
    )
    if not variables:
        raise ValueError(f"{source} has no declared Tecplot variables.")
    if len(variables) != len(set(variables)):
        raise ValueError(f"{source} contains duplicate Tecplot variable names.")

    zone_text = variable_section[zone_match.end():]
    node_match = re.search(r"\bNodes\s*=\s*(\d+)", zone_text, re.IGNORECASE)
    if node_match:
        expected_rows = int(node_match.group(1))
    else:
        dimensions = {
            name.lower(): int(value)
            for name, value in re.findall(
                r"\b([ijk])\s*=\s*(\d+)",
                zone_text,
                re.IGNORECASE,
            )
        }
        if len(dimensions) < 2:
            raise ValueError(
                f"{source} has no Tecplot node count or structured dimensions."
            )
        expected_rows = math.prod(dimensions.values())

    if expected_rows <= 0:
        raise ValueError(f"{source} declares an empty Tecplot zone.")
    if not re.search(
        r"(?:DATAPACKING|F)\s*=\s*POINT\b",
        zone_text,
        re.IGNORECASE,
    ):
        raise ValueError(f"{source} is not Tecplot point-packed data.")

    return variables, expected_rows


def _native_unit(variable):
    normalized = variable.lower().replace(" ", "")
    if normalized.endswith("_m"):
        return "m"
    if normalized.endswith("_s"):
        return "s"
    if normalized.endswith("_k"):
        return "K"
    if re.search(r"/(?:d|uinf|u_inf(?:\^?2)?)(?:$|[^\w])", normalized):
        return "dimensionless"
    if re.search(r"/\([^)]*\)", normalized):
        return "dimensionless"
    return None


def _read_tecplot_file(zip_file, filename, device):
    try:
        with zip_file.open(filename) as binary_file:
            with io.TextIOWrapper(
                binary_file,
                encoding="utf-8-sig",
                newline="",
            ) as text_file:
                header_lines = []
                for line in text_file:
                    header_lines.append(line)
                    if re.search(
                        r"(?:DATAPACKING|F)\s*=\s*POINT\b",
                        line,
                        re.IGNORECASE,
                    ):
                        break
                else:
                    raise ValueError(
                        f"{filename} ended before a Tecplot POINT data declaration."
                    )

                line_number = len(header_lines)
                type_line = text_file.readline()
                pending_line = None
                if re.match(r"\s*DT\s*=", type_line, re.IGNORECASE):
                    header_lines.append(type_line)
                    line_number += 1
                    while ")" not in type_line:
                        type_line = text_file.readline()
                        if not type_line:
                            raise ValueError(
                                f"{filename} has an incomplete Tecplot DT declaration."
                            )
                        header_lines.append(type_line)
                        line_number += 1
                else:
                    pending_line = type_line or None

                variables, expected_rows = _parse_tecplot_header(
                    header_lines,
                    filename,
                )
                values = array("f")
                invalid_line_numbers = []
                records_seen = 0

                while records_seen < expected_rows:
                    if pending_line is not None:
                        line = pending_line
                        pending_line = None
                    else:
                        line = text_file.readline()
                    if not line:
                        break
                    line_number += 1
                    tokens = line.split()
                    if not tokens:
                        continue

                    records_seen += 1
                    if len(tokens) != len(variables):
                        invalid_line_numbers.append(line_number)
                        continue

                    try:
                        row = [float(token) for token in tokens]
                    except ValueError:
                        invalid_line_numbers.append(line_number)
                        continue

                    if not all(math.isfinite(value) for value in row):
                        invalid_line_numbers.append(line_number)
                        continue

                    values.extend(row)

    except UnicodeDecodeError as exc:
        raise ValueError(f"{filename} is not valid UTF-8 Tecplot data.") from exc

    missing_rows = expected_rows - records_seen
    if invalid_line_numbers or missing_rows:
        details = []
        if invalid_line_numbers:
            preview = ", ".join(
                str(number) for number in invalid_line_numbers[:5]
            )
            suffix = "..." if len(invalid_line_numbers) > 5 else ""
            details.append(
                f"{len(invalid_line_numbers)} invalid row(s) at line(s) "
                f"{preview}{suffix}"
            )
        if missing_rows:
            details.append(f"{missing_rows} missing row(s)")
        warnings.warn(
            f"Skipped or missing data in {filename}: {'; '.join(details)}.",
            DatasetWarning,
            stacklevel=2,
        )

    rows_loaded = len(values) // len(variables)
    if rows_loaded == 0:
        raise ValueError(f"{filename} contains no valid Tecplot point rows.")

    tensor = (
        torch.frombuffer(values, dtype=torch.float32)
        .clone()
        .reshape(rows_loaded, len(variables))
        .to(device=device)
    )
    return RawDatasetFile(
        values=tensor,
        variables=variables,
        units={variable: _native_unit(variable) for variable in variables},
        expected_rows=expected_rows,
        invalid_rows=len(invalid_line_numbers),
        missing_rows=missing_rows,
    )


def load_raw_dataset(
    zip_path: str | Path,
    device: str | torch.device = "cpu",
) -> dict[str, RawDatasetFile]:
    """
    Load Tecplot ASCII point-data files from experimental dataset archives.

    Numeric values are returned unchanged in the archive's native units;
    variable names and recognized unit labels are preserved per file. Unknown
    units are reported as None. Invalid and absent rows are warned about and
    counted on each RawDatasetFile result. Other archive members such as layout
    packages, documents, and spreadsheets are not parsed.
    """
    archive_path = Path(zip_path)
    if not archive_path.exists():
        raise FileNotFoundError(f"Dataset ZIP file not found: {archive_path}")

    try:
        with zipfile.ZipFile(archive_path, "r") as zip_file:
            data_files = sorted(
                name
                for name in zip_file.namelist()
                if name.lower().endswith(".dat")
            )
            if not data_files:
                raise ValueError(
                    f"No Tecplot .dat files found in {archive_path}."
                )

            return {
                filename: _read_tecplot_file(zip_file, filename, device)
                for filename in data_files
            }
    except zipfile.BadZipFile as exc:
        raise ValueError(
            f"Invalid dataset ZIP archive: {archive_path}"
        ) from exc


def normalize_ir_temperature(
    values,
    input_unit: str = "C",
    temperature_scale: float | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Convert IR temperatures to Kelvin and optionally scale for PINN input.

    The experimental IR archive stores temperatures in degrees Celsius.  Passing
    ``temperature_scale`` (250 K is used by the current PINN trainer) returns
    an additional dimensionless training value without changing the archive.
    """
    if isinstance(values, torch.Tensor):
        tensor = values.detach().to(device=device, dtype=torch.float32)
    else:
        try:
            tensor = torch.as_tensor(values, dtype=torch.float32, device=device)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("IR temperatures must contain numeric values.") from exc

    normalized_unit = input_unit.strip().lower()
    if normalized_unit in {"c", "celsius", "degc", "deg_c"}:
        tensor = tensor + 273.15
    elif normalized_unit not in {"k", "kelvin", "degk", "deg_k"}:
        raise ValueError(
            f"Unsupported IR temperature unit: {input_unit}"
        )

    if not torch.isfinite(tensor).all():
        raise ValueError("IR temperature data contains non-finite values.")
    if torch.any(tensor < 0):
        raise ValueError("IR temperatures cannot be below absolute zero.")

    if temperature_scale is not None:
        if temperature_scale <= 0 or not math.isfinite(temperature_scale):
            raise ValueError("temperature_scale must be a positive finite value.")
        tensor = tensor / temperature_scale

    return tensor


def normalize_ir_temperature_for_pinn(
    values,
    temperature_scale: float = 250.0,
    input_unit: str = "C",
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Convenience helper for normalized Kelvin values used by PINN training."""
    return normalize_ir_temperature(
        values,
        input_unit=input_unit,
        temperature_scale=temperature_scale,
        device=device,
    )
