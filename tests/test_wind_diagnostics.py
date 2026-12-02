"""El diagnóstico usa la hora del objetivo, pondera soporte y no rellena huecos."""
import json

import numpy as np
import pandas as pd
import pytest

from energy_dispatch.evaluation.wind_diagnostics import (
    clock_summary,
    json_records,
    minute_errors,
)
from energy_dispatch.features.t15 import TARGET, TARGET_TIME
from energy_dispatch.models.t15 import to_output


@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("chunk_size", [1, 17, 65536])
def test_streams_json_array(tmp_path, indent, chunk_size):
    records = [{"station_id": "estación", "wind": 22.3}, {"wind": 21}, {}]
    path = tmp_path / "readings.json"
    path.write_text(json.dumps(records, indent=indent, ensure_ascii=False), encoding="utf-8")
    assert list(json_records(path, chunk_size=chunk_size)) == records


def test_stream_rejects_truncated_array(tmp_path):
    path = tmp_path / "readings.json"
    path.write_text('[{"wind": 22}', encoding="utf-8")
    with pytest.raises(ValueError):
        list(json_records(path))


def test_minute_error_uses_target_clock_and_available_samples():
    index = pd.to_datetime(["2026-07-12T21:45Z", "2026-07-13T21:45Z",
                            "2026-07-13T22:00Z"])
    test = pd.DataFrame({
        "now": [29.0, 25.0, 22.0], TARGET: [22.0, 22.0, 23.0],
        TARGET_TIME: index + pd.Timedelta("15min"),
    }, index=index)
    result = minute_errors(test, {"persistencia": test["now"].to_numpy()})
    assert result.loc[(18, 0), "n"] == 2
    assert result.loc[(18, 15), "n"] == 1
    expected = abs(to_output([29, 25], "wind") - to_output([22, 22], "wind")).mean()
    assert result.loc[(18, 0), "mae_persistencia_kw"] == pytest.approx(expected)
    assert result.loc[(18, 0), "mae_viento_persistencia_kmh"] == 5


def test_clock_statistics_do_not_bridge_absent_instants():
    index = pd.to_datetime(["2026-07-12T21:55Z", "2026-07-12T22:00Z",
                            "2026-07-13T21:55Z", "2026-07-13T22:00Z"])
    instants = pd.DataFrame({"park_wind_kmh": [29.0, 22.0, 21.0, 22.0]}, index=index)
    result = clock_summary(instants)
    assert result.loc[(17, 55), "n_pares_5min"] == 0
    assert np.isnan(result.loc[(17, 55), "salto_abs_5min_kmh"])
    assert result.loc[(18, 0), "n_pares_5min"] == 2
    assert result.loc[(18, 0), "salto_abs_5min_kmh"] == 4
    assert result.loc[(18, 0), "std_entre_dias_kmh"] == 0
