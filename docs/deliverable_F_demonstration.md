# 交付物 F：演示案例

**范围**：一次从自然语言题面到可运行数学模型的完整演示，以及验证器在
典型错误上的判定行为。

**完成状态**：本文档由 `scripts/build_deliverable_f.py` 自动生成，其中每一个
模型、每一个判定都由当前代码实际运行产生，不存在手写的示意性输出。

---

## F.1 演示的总体结构

一次完整演示包含五步，每一步都留下可追溯的产物：

```
题面 (ProblemPublic)
   │  prompts.build_prompt_from_record
   ▼
提示词 (只含公开字段)
   │  策略生成
   ▼
候选 ModelIR (JSON)
   │  ir/parser (白名单 AST，有界资源)
   ▼
规范化 CanonicalIR (对齐 + 等价变换)
   │  verify/{lp,ode,pde}
   ▼
验证报告 (PASS / FAIL / UNKNOWN + 证书)
   │  artifacts/exporters
   ▼
多格式产物 (.lp / Python / LaTeX)
```

下面的三个案例分别走 LP、ODE、PDE 三条路径。

## F.2 LP 的端到端演示

**题目**：`LP-00241`（模板 `lp_diet_v1`）

### 题面

> 某食堂需要安排每日膳食。每份食品甲价格 7 元，提供 4 克蛋白质和 9 千卡热量；每份食品乙价格 5 元，提供 5 克蛋白质和 7 千卡热量；每份食品丙价格 6 元，提供 4 克蛋白质和 11 千卡热量。每天至少需要 19 克蛋白质，热量摄入不得超过 41 千卡。每种食品可以买任意非负份数。请给出使总花费最小的方案。

### 参考 ModelIR

```json
{
  "schema_version": "mir-v1",
  "task_type": "LP",
  "status": "complete",
  "symbols": [
    {
      "id": "f0",
      "role": "decision",
      "unit": "份",
      "meaning": "食品甲的购买份数"
    },
    {
      "id": "f1",
      "role": "decision",
      "unit": "份",
      "meaning": "食品乙的购买份数"
    },
    {
      "id": "f2",
      "role": "decision",
      "unit": "份",
      "meaning": "食品丙的购买份数"
    }
  ],
  "parameters": [],
  "domains": [
    {
      "variable": "f0",
      "lower": {
        "op": "rational",
        "num": 0,
        "den": 1
      },
      "upper": null,
      "lower_inclusive": true,
      "upper_inclusive": true
    },
    {
      "variable": "f1",
      "lower": {
        "op": "rational",
        "num": 0,
        "den": 1
      },
      "upper": null,
      "lower_inclusive": true,
      "upper_inclusive": true
    },
    {
      "variable": "f2",
      "lower": {
        "op": "rational",
        "num": 0,
        "den": 1
      },
      "upper": null,
      "lower_inclusive": true,
      "upper_inclusive": true
    }
  ],
  "source_bindings": [
    {
      "symbol_id": "f0",
      "entity": "食品食品甲",
      "quantity": "份数"
    },
    {
      "symbol_id": "f1",
      "entity": "食品食品乙",
      "quantity": "份数"
    },
    {
      "symbol_id": "f2",
      "entity": "食品食品丙",
      "quantity": "份数"
    }
  ],
  "objective": {
    "sense": "minimize",
    "expression": {
      "op": "add",
      "args": [
        {
          "op": "mul",
          "args": [
            {
              "op": "rational",
              "num": 7,
              "den": 1
            },
            {
              "op": "symbol",
              "id": "f0"
            }
          ]
        },
        {
          "op": "mul",
          "args": [
            {
              "op": "rational",
              "num": 5,
              "den": 1
            },
            {
              "op": "symbol",
              "id": "f1"
            }
          ]
        },
        {
          "op": "mul",
          "args": [
            {
              "op": "rational",
              "num": 6,
              "den": 1
            },
            {
              "op": "symbol",
              "id": "f2"
            }
          ]
        }
      ]
    }
  },
  "constraints": [
    {
      "lhs": {
        "op": "add",
        "args": [
          {
            "op": "mul",
            "args": [
              {
                "op": "rational",
                "num": 4,
                "den": 1
              },
              {
                "op": "symbol",
                "id": "f0"
              }
            ]
          },
          {
            "op": "mul",
            "args": [
              {
                "op": "rational",
                "num": 5,
                "den": 1
              },
              {
                "op": "symbol",
                "id": "f1"
              }
            ]
          },
          {
            "op": "mul",
            "args": [
              {
                "op": "rational",
                "num": 4,
                "den": 1
              },
              {
                "op": "symbol",
                "id": "f2"
              }
            ]
          }
        ]
      },
      "relation": ">=",
      "rhs": {
        "op": "rational",
        "num": 19,
        "den": 1
      }
    },
    {
      "lhs": {
        "op": "add",
        "args": [
          {
            "op": "mul",
            "args": [
              {
                "op": "rational",
                "num": 9,
                "den": 1
              },
              {
                "op": "symbol",
                "id": "f0"
              }
            ]
          },
          {
            "op": "mul",
            "args": [
              {
                "op": "rational",
                "num": 7,
                "den": 1
              },
              {
                "op": "symbol",
                "id": "f1"
              }
            ]
          },
          {
            "op": "mul",
            "args": [
              {
                "op": "rational",
                "num": 11,
                "den": 1
              },
              {
                "op": "symbol",
                "id": "f2"
              }
            ]
          }
        ]
      },
      "relation": "<=",
      "rhs": {
        "op": "rational",
        "num": 41,
        "den": 1
      }
    }
  ]
}
```

### 验证器对参考规格的判定

- 判定：`PASS`
- 证据等级：`EXACT_IN_SCOPE`
- `declarations` = 1.0：variable sets identical
- `parameter_domain` = 1.0：objective constant identical
- `conditions` = 1.0：variable bounds identical
- `core_relations` = 1.0：the feasible sets are identical

### 验证器对缺陷候选的判定

- 判定：`FAIL`
- 失败类别：`SPECIFICATION`
- `declarations` = 1.0：variable sets identical
- `parameter_domain` = 1.0：objective constant identical
- `conditions` = 1.0：variable bounds identical
- `core_relations` = 0.0：a reference constraint has no equivalent in the candidate: ((((0, 0, 1), Fraction(-4, 1)), ((0, 1, 0), Fraction(-5, 1)), ((1, 0, 0), Fraction(-4, 1))), Fraction(19, 1), '<=')
- 证书：`a reference constraint has no equivalent in the candidate: ((((0, 0, 1), Fraction(-4, 1)), ((0, 1, 0), Fraction(-5, 1)), ((1, 0, 0), Fraction(-4, 1))), Fraction(19, 1), '<=')`

### 导出产物

**CPLEX `.lp` 格式**

```text
\ LP-00241
MINIMIZE
 7 f0 + 5 f1 + 6 f2
Subject To
 c1: 4 f0 + 5 f1 + 4 f2 >= 19
 c2: 9 f0 + 7 f1 + 11 f2 <= 41
Bounds
 f0 >= 0
 f1 >= 0
 f2 >= 0
END

```

## F.2 ODE 的端到端演示

**题目**：`ODE-00301`（模板 `ode_cooling_v1`）

### 题面

> 一壶水初温为 83 摄氏度，放在室温 19 摄氏度的环境中。按牛顿冷却定律，水温的下降速率正比于水温与室温之差，比例常数为 5（单位：1/小时）。求接下来 7 小时内水温的变化。

### 参考 ModelIR

```json
{
  "schema_version": "mir-v1",
  "task_type": "ODE",
  "status": "complete",
  "symbols": [
    {
      "id": "t",
      "role": "independent",
      "coordinate_kind": "time",
      "unit": "hour",
      "meaning": "经过的时间"
    },
    {
      "id": "T",
      "role": "state",
      "depends_on": [
        "t"
      ],
      "unit": "kelvin",
      "meaning": "水温"
    }
  ],
  "parameters": [
    {
      "id": "k",
      "value": {
        "num": 5,
        "den": 1
      },
      "unit": "1/hour"
    },
    {
      "id": "Ta",
      "value": {
        "num": 19,
        "den": 1
      },
      "unit": "kelvin"
    },
    {
      "id": "T0",
      "value": {
        "num": 83,
        "den": 1
      },
      "unit": "kelvin"
    }
  ],
  "domains": [
    {
      "variable": "t",
      "lower": {
        "op": "rational",
        "num": 0,
        "den": 1
      },
      "upper": {
        "op": "rational",
        "num": 7,
        "den": 1
      },
      "lower_inclusive": true,
      "upper_inclusive": true
    }
  ],
  "source_bindings": [
    {
      "symbol_id": "T",
      "entity": "水",
      "quantity": "温度"
    }
  ],
  "equations": [
    {
      "lhs": {
        "op": "derivative",
        "field": "T",
        "orders": {
          "t": 1
        }
      },
      "rhs": {
        "op": "mul",
        "args": [
          {
            "op": "rational",
            "num": -1,
            "den": 1
          },
          {
            "op": "mul",
            "args": [
              {
                "op": "symbol",
                "id": "k"
              },
              {
                "op": "add",
                "args": [
                  {
                    "op": "symbol",
                    "id": "T"
                  },
                  {
                    "op": "mul",
                    "args": [
                      {
                        "op": "rational",
                        "num": -1,
                        "den": 1
                      },
                      {
                        "op": "symbol",
                        "id": "Ta"
                      }
                    ]
                  }
                ]
              }
            ]
          }
        ]
      }
    }
  ],
  "initial_conditions": [
    {
      "at": {
        "t": {
          "op": "rational",
          "num": 0,
          "den": 1
        }
      },
      "lhs": {
        "op": "symbol",
        "id": "T"
      },
      "rhs": {
        "op": "symbol",
        "id": "T0"
      }
    }
  ]
}
```

### 验证器对参考规格的判定

- 判定：`PASS`
- 证据等级：`EXACT_IN_SCOPE`
- `declarations` = 1.0：state variables identical
- `parameter_domain` = 1.0：all parameter values identical
- `core_relations` = 1.0：vector field identical
- `conditions` = 1.0：initial conditions and time domain identical

### 验证器对缺陷候选的判定

- 判定：`FAIL`
- 失败类别：`SPECIFICATION`
- `declarations` = 1.0：state variables identical
- `parameter_domain` = 1.0：all parameter values identical
- `core_relations` = 0.0：right-hand side of 'T' differs: -95 + 5*T vs 95 + -5*T

### 导出产物

**可运行的 Python 右端函数**

```python
def rhs_ODE_00301(t, T, k, Ta, T0):
    """The right-hand side of the model."""
    # The parameters are arguments, so the function is self-contained.
    dT = -1 * (k * (T + -1 * (Ta)))
    return (dT)

```

## F.2 PDE 的端到端演示

**题目**：`PDE-00141`（模板 `pde_heat_v1`）

### 题面

> 一根长度为 3/1 米的均匀金属棒，热扩散系数为 5/4 平方米每秒。棒上各点的温度偏差满足一维热传导方程。棒的两端保持温度不变（偏差为零）。初始温度偏差按正弦分布。考察时间范围 0 到 3 秒。写出控制方程、初始条件和边界条件。

### 参考 ModelIR

```json
{
  "schema_version": "mir-v1",
  "task_type": "PDE",
  "status": "complete",
  "symbols": [
    {
      "id": "x",
      "role": "independent",
      "coordinate_kind": "space",
      "unit": "meter",
      "meaning": "棒上的位置"
    },
    {
      "id": "t",
      "role": "independent",
      "coordinate_kind": "time",
      "unit": "second",
      "meaning": "经过的时间"
    },
    {
      "id": "u",
      "role": "state",
      "depends_on": [
        "x",
        "t"
      ],
      "unit": "kelvin",
      "meaning": "温度偏差"
    }
  ],
  "parameters": [
    {
      "id": "kappa",
      "value": {
        "num": 5,
        "den": 4
      },
      "unit": "m^2/s"
    },
    {
      "id": "L",
      "value": {
        "num": 3,
        "den": 1
      },
      "unit": "meter"
    },
    {
      "id": "T",
      "value": {
        "num": 3,
        "den": 1
      },
      "unit": "second"
    }
  ],
  "domains": [
    {
      "variable": "x",
      "lower": {
        "op": "rational",
        "num": 0,
        "den": 1
      },
      "upper": {
        "op": "symbol",
        "id": "L"
      },
      "lower_inclusive": true,
      "upper_inclusive": true
    },
    {
      "variable": "t",
      "lower": {
        "op": "rational",
        "num": 0,
        "den": 1
      },
      "upper": {
        "op": "symbol",
        "id": "T"
      },
      "lower_inclusive": true,
      "upper_inclusive": true
    }
  ],
  "source_bindings": [
    {
      "symbol_id": "u",
      "entity": "金属棒",
      "quantity": "温度"
    }
  ],
  "equations": [
    {
      "lhs": {
        "op": "derivative",
        "field": "u",
        "orders": {
          "t": 1
        }
      },
      "rhs": {
        "op": "mul",
        "args": [
          {
            "op": "symbol",
            "id": "kappa"
          },
          {
            "op": "derivative",
            "field": "u",
            "orders": {
              "x": 2
            }
          }
        ]
      }
    }
  ],
  "initial_conditions": [
    {
      "at": {
        "t": {
          "op": "rational",
          "num": 0,
          "den": 1
        }
      },
      "lhs": {
        "op": "field",
        "id": "u"
      },
      "rhs": {
        "op": "rational",
        "num": 0,
        "den": 1
      }
    }
  ],
  "boundary_conditions": [
    {
      "boundary_id": "x_lower",
      "operator": {
        "op": "field",
        "id": "u"
      },
      "rhs": {
        "op": "rational",
        "num": 0,
        "den": 1
      }
    },
    {
      "boundary_id": "x_upper",
      "operator": {
        "op": "field",
        "id": "u"
      },
      "rhs": {
        "op": "rational",
        "num": 0,
        "den": 1
      }
    }
  ],
  "geometry": {
    "kind": "interval",
    "spatial_coordinates": [
      "x"
    ],
    "length": {
      "op": "symbol",
      "id": "L"
    }
  }
}
```

### 验证器对参考规格的判定

- 判定：`PASS`
- 证据等级：`EXACT_IN_SCOPE`
- `declarations` = 1.0：field identical
- `parameter_domain` = 1.0：shared parameter values identical
- `core_relations` = 1.0：operator and source identical
- `conditions` = 1.0：domain, initial and boundary conditions identical

### 验证器对缺陷候选的判定

- 判定：`FAIL`
- 失败类别：`SPECIFICATION`
- `declarations` = 1.0：field identical
- `parameter_domain` = 1.0：shared parameter values identical
- `core_relations` = 1.0：operator and source identical
- `conditions` = 0.0：boundary condition ('x_lower', ()) differs: 999 vs 0

### 导出产物

**LaTeX 表述**

```latex
\paragraph{PDE-00141}
\[ \frac{\partial^{1} \mathit{u}}{\partial \mathit{t}^{1}} = \mathit{kappa} \left(\frac{\partial^{2} \mathit{u}}{\partial \mathit{x}^{2}}\right) \]
Initial conditions:
\[ \mathit{u} = 0 \]
Boundary conditions:
\[ \mathit{u} = 0 \]
\[ \mathit{u} = 0 \]

```

## F.3 验证器在典型错误上的行为

下表中的每一行都是一次真实的验证调用（不是构造出来的示意）。

| 案例 | 缺陷 | 判定 | 失败类别 | 关键信息 |
|---|---|---|---|---|
| `LP-00241` | 把第一条约束的关系符由 `<=` 翻转为 `>=` | `FAIL` | `SPECIFICATION` | a reference constraint has no equivalent in the candidate: ((((0, 0, 1), Fraction(-4, 1)), ((0, 1, 0), Fraction(-5, 1)), ((1, 0, 0), Fraction(-4, 1))), Fraction(19, 1), '<=') |
| `ODE-00301` | 把方程右端整体取负 | `FAIL` | `SPECIFICATION` | right-hand side of 'T' differs: -95 + 5*T vs 95 + -5*T |
| `PDE-00141` | 把第一条边界条件的右端改成 999 | `FAIL` | `SPECIFICATION` | boundary condition ('x_lower', ()) differs: 999 vs 0 |

## F.4 验证器审计矩阵

审计在冻结的测试集上进行，案例分三类：正例（参考本身）、等价变体
（重命名、等价改写）、缺陷变体（各类具体错误）。判定结果与期望的
一致率即为审计指标。

```
The verifier audit
cases: 380  (positive 60, equivalent 100, defective 160)
  the false acceptance rate : 0.000   (a defective answer that was accepted)
  the false rejection rate  : 0.000   (an equivalent answer that was rejected)
  the undecidable rate      : 0.000   (a correct answer the verifier could not decide)
  the overall agreement     : 1.000
by defect type
------------------------------------------------------------------------------
defect type                      cases    ok  accept  reject   unk
boundary_condition_dropped          20    20       0       0     0
coefficient_wrong                   20    20       0       0     0
constraint_added                    20    20       0       0     0
constraint_dropped                  20    20       0       0     0
constraint_relation_flipped         20    20       0       0     0
constraint_scaled                   20    20       0       0     0
constraint_sides_swapped            20    20       0       0     0
equation_scaled                     40    40       0       0     0
initial_condition_dropped           40    40       0       0     0
none                                60    60       0       0     0
objective_scaled                    20    20       0       0     0
objective_sense_flipped             20    20       0       0     0
variable_rename                     60    60       0       0     0
Wrote the matrix to runs/audit_test\audit_matrix.json
The verifier rejects every defective case in this audit.
```

审计矩阵的完整机器可读版本在 `runs/audit_test/audit_matrix.json`，
每一条记录包含：题目 id、模板 id、案例类别、缺陷类型、期望判定、
实际判定、失败类别、以及 `UNKNOWN` 的原因。

