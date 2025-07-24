# Pipeline Implementations

This folder contains 4 different types of pipelines for feature selection workflows, each designed for different use cases and complexity levels.

## Overview

Think of pipelines as different ways to organize and run your feature selection methods. Each pipeline type has its own strengths and ideal use cases.

## The 4 Pipeline Types

### 1. BasicPipeline 📚
**File:** `basic.py`

**What it does:** Runs feature selection methods **one after another** in sequence.

**Real-world analogy:** Like an assembly line where each worker does their job and passes the result to the next worker.

**Example workflow:**
```
Step 1: Remove low variance features (2000 → 1800 features)
Step 2: Remove correlated features (1800 → 1500 features)  
Step 3: ANOVA selection (1500 → 100 features)
Step 4: Lasso selection (100 → 50 features)
```

**When to use:**
- ✅ **Simple workflows** where each step depends on the previous one
- ✅ **Most common use case** - great for getting started
- ✅ When you want **predictable, linear processing**
- ✅ **Learning and prototyping**

**Code example:**
```python
from src.implementations.pipelines import BasicPipeline, BasicPipelineStep
from src.implementations.selectors import VarianceThresholdSelector, ANOVASelector

# Create pipeline steps
steps = [
    BasicPipelineStep(VarianceThresholdSelector(threshold=0.01), name="remove_variance"),
    BasicPipelineStep(ANOVASelector(k=100, mode='classification'), name="anova_selection")
]

# Create and run pipeline
pipeline = BasicPipeline(steps, name="simple_pipeline")
result = pipeline.run(X, y)
```

---

### 2. ParallelPipeline ⚡
**File:** `parallel.py`

**What it does:** Runs multiple feature selection methods **at the same time** using multiple CPU cores.

**Real-world analogy:** Like having multiple chefs cooking different dishes simultaneously in a kitchen.

**Example workflow:**
```
All running at the same time on your 2000 features:
- Worker 1: ANOVA selection → 200 features
- Worker 2: Mutual Information → 150 features  
- Worker 3: Random Forest → 180 features
- Worker 4: Lasso selection → 120 features

Then combine results → Final 50 most important features
```

**When to use:**
- ✅ **Large datasets** where speed matters
- ✅ When you want to **compare multiple methods** on the same data
- ✅ **Multi-core machines** (you can use all your CPU power)
- ✅ When methods are **independent** of each other
- ✅ **Production environments** with performance requirements

**Code example:**
```python
from src.implementations.pipelines import ParallelPipeline, ParallelPipelineStep, ParallelGroup

# Create parallel steps
parallel_steps = [
    ParallelPipelineStep(ANOVASelector(k=100), name="anova"),
    ParallelPipelineStep(MutualInfoSelector(k=100), name="mutual_info"),
    ParallelPipelineStep(RandomForestSelector(n_features_to_select=100), name="rf")
]

# Create parallel group
group = ParallelGroup(name="statistical_methods", steps=parallel_steps, max_workers=3)

# Create pipeline
pipeline = ParallelPipeline(parallel_groups=[group], max_workers=4)
result = pipeline.run(X, y)
```

---

### 3. ConditionalPipeline 🧠
**File:** `conditional.py`

**What it does:** **Smart pipeline** that decides which methods to run based on your data characteristics.

**Real-world analogy:** Like a smart doctor who chooses different tests based on your symptoms.

**Example workflow:**
```
IF dataset has > 10,000 features:
    → Use PCA first to reduce dimensionality
ELSE IF dataset has missing values > 20%:
    → Use missing value removal first
ELSE IF dataset has high correlation:
    → Use correlation removal first

THEN continue with statistical methods
```

**When to use:**
- ✅ **Different types of datasets** that need different approaches
- ✅ **Automated workflows** where you don't know the data beforehand  
- ✅ **Smart preprocessing** that adapts to data quality
- ✅ **Production systems** that handle various data types
- ✅ **Robust pipelines** that handle edge cases

**Code example:**
```python
from src.implementations.pipelines import ConditionalPipeline, ConditionalPipelineStep, ConditionFunctions

# Create conditional steps
steps = [
    ConditionalPipelineStep(
        selector=DropMissingSelector(threshold=0.2),
        conditions=[ConditionFunctions.missing_values_threshold(0.1)],
        name="remove_missing_if_needed"
    ),
    ConditionalPipelineStep(
        selector=PCASelector(n_components=0.95),
        conditions=[ConditionFunctions.min_features(1000)],
        name="pca_if_high_dimensional"
    )
]

pipeline = ConditionalPipeline(steps, name="adaptive_pipeline")
result = pipeline.run(X, y)
```

---

### 4. CompositePipeline 🏗️
**File:** `composite.py`

**What it does:** **Combines multiple pipelines** into complex workflows. Like building with LEGO blocks.

**Real-world analogy:** Like a factory with multiple assembly lines that feed into each other.

**Example workflow:**
```
Pipeline 1 (Preprocessing): Basic cleaning
    ↓
Pipeline 2 (Statistical): ANOVA + Mutual Info (parallel)
    ↓  
Pipeline 3 (Model-based): Lasso + Random Forest (parallel)
    ↓
Pipeline 4 (Final): Forward selection
```

**When to use:**
- ✅ **Complex workflows** with multiple stages
- ✅ **Reusable components** you want to mix and match
- ✅ **Enterprise applications** with sophisticated logic
- ✅ **Research experiments** comparing different pipeline strategies
- ✅ **Modular design** where you build once, use many times

**Code example:**
```python
from src.implementations.pipelines import CompositePipeline, PipelineComponent

# Create reusable components
preprocessing = PipelineComponent(
    name="preprocessing",
    pipeline=BasicPipeline([...])  # Basic cleaning steps
)

feature_selection = PipelineComponent(
    name="feature_selection", 
    pipeline=ParallelPipeline([...])  # Parallel selection methods
)

# Combine into composite pipeline
pipeline = CompositePipeline(
    components=[preprocessing, feature_selection],
    composition_mode=CompositionMode.SEQUENTIAL
)
result = pipeline.run(X, y)
```

---

## Visual Comparison

```
🔄 BASIC PIPELINE (Sequential):
Data → Method1 → Method2 → Method3 → Result

⚡ PARALLEL PIPELINE (Simultaneous):
Data → Method1 ↘
     → Method2 → Combine → Result  
     → Method3 ↗

🧠 CONDITIONAL PIPELINE (Smart):
Data → Check conditions → Choose methods → Result

🏗️ COMPOSITE PIPELINE (Complex):
Data → SubPipeline1 → SubPipeline2 → SubPipeline3 → Result
```

## Performance & Complexity Comparison

| Pipeline Type | Speed | Memory | Complexity | Learning Curve | Use Case |
|---------------|-------|--------|------------|----------------|----------|
| **Basic** | 🐌 Slower | 💚 Low | 😊 Simple | ⭐ Easy | Learning, simple tasks |
| **Parallel** | 🚀 Fast | 🟡 Medium | 😐 Medium | ⭐⭐ Moderate | Production, large data |
| **Conditional** | 🏃 Smart | 💚 Low | 🤔 Complex | ⭐⭐⭐ Advanced | Automated systems |
| **Composite** | 🏗️ Flexible | 🟡 Medium | 😰 Very Complex | ⭐⭐⭐⭐ Expert | Research, enterprise |

## Which Pipeline Should You Choose?

### **For Beginners:**
Start with **BasicPipeline** - it's simple, predictable, and covers most use cases.

### **For Performance:**
Use **ParallelPipeline** when you have:
- Large datasets (>10,000 features)
- Multi-core machines
- Time constraints
- Independent methods to compare

### **For Automation:**
Use **ConditionalPipeline** when you have:
- Different types of datasets
- Unknown data characteristics
- Need for robust preprocessing
- Production systems

### **For Complex Research:**
Use **CompositePipeline** when you have:
- Multi-stage workflows
- Reusable components
- Complex experimental designs
- Enterprise applications

## Common Patterns

### **Preprocessing + Selection Pattern:**
```python
# Use BasicPipeline for simple sequential workflow
steps = [
    BasicPipelineStep(DropMissingSelector(), name="clean"),
    BasicPipelineStep(VarianceThresholdSelector(), name="filter"),
    BasicPipelineStep(ANOVASelector(k=100), name="select")
]
```

### **Method Comparison Pattern:**
```python
# Use ParallelPipeline to compare multiple methods
parallel_steps = [
    ParallelPipelineStep(ANOVASelector(k=100), name="anova"),
    ParallelPipelineStep(LassoSelector(), name="lasso"), 
    ParallelPipelineStep(RandomForestSelector(n_features_to_select=100), name="rf")
]
```

### **Adaptive Processing Pattern:**
```python
# Use ConditionalPipeline for smart data-driven decisions
steps = [
    ConditionalPipelineStep(
        PCASelector(n_components=0.95),
        conditions=[ConditionFunctions.min_features(1000)]
    )
]
```

### **Multi-Stage Research Pattern:**
```python
# Use CompositePipeline for complex experiments
components = [
    preprocessing_component,
    feature_selection_component,
    validation_component
]
```

## Getting Started

1. **Start simple:** Use `BasicPipeline` for your first implementations
2. **Add parallelism:** Move to `ParallelPipeline` when you need speed
3. **Add intelligence:** Use `ConditionalPipeline` for robust automation
4. **Scale complexity:** Use `CompositePipeline` for advanced research

## Performance Tips

- **BasicPipeline:** Optimize individual selectors, use caching
- **ParallelPipeline:** Match `max_workers` to your CPU cores
- **ConditionalPipeline:** Design efficient condition functions
- **CompositePipeline:** Profile and optimize bottleneck components

## Examples in the Codebase

Check these files for complete examples:
- `cli/run_pipeline.py` - Production pipeline interface with all pipeline types
- `run_pipeline_from_code.py` - Python API usage examples
- `experiments/run_experiments.py` - Production pipeline usage

## Further Reading

- **Interface documentation:** `src/interfaces/pipeline.py`
- **Production interface:** `cli/run_pipeline.py` with `--demo` flag
- **Test examples:** `tests/unit/implementations/test_pipeline.py` 