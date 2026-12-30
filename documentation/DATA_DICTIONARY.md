# AI4I equipment readings and labels

| CSV input field | Kind | Unit or values | Use |
|---|---|---|---|
| `Type` | Categorical | `L`, `M`, `H` | Training-fitted one-hot encoding in the order `Type_L`, `Type_M`, `Type_H`. |
| `Air temperature [K]` | Numeric | Kelvin | Retain original unit. |
| `Process temperature [K]` | Numeric | Kelvin | Retain original unit. |
| `Rotational speed [rpm]` | Numeric | Revolutions per minute | Retain original unit. |
| `Torque [Nm]` | Numeric | Newton-metres | Retain original unit. |
| `Tool wear [min]` | Numeric | Minutes | Retain original unit. |
| `Machine failure` | Target | `0` no failure, `1` failure | First column of the training and validation channels. Stored separately for evaluation. |
| `UDI` | Row identifier | Unique integer | Renamed `record_id` in split and label files. Excluded from model features. |
| `Product ID` | Product identifier | Text | Excluded from model features. |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | Failure indicators | Binary flags | Excluded from model features because they encode failure-mode information. |

The first three encoded columns are the category indicators. The five numeric fields follow in table order. `preprocessing/feature_schema.json` is the saved client schema and its checksum is recorded in the split summary. [UCI AI4I dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
