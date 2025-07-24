# Test Suite

This folder contains the comprehensive test suite for the feature selection framework, with 101 passing tests covering all components.

## Test Structure

### Root Level Tests (`tests/`)
Integration and high-level component tests:

- **`test_data_loader.py`** - Data loading functionality tests
- **`test_preprocessing.py`** - Data preprocessing tests  
- **`test_regression.py`** - Regression model tests
- **`test_selectors.py`** - Legacy selector interface tests

### Unit Tests (`tests/unit/`)
Detailed unit tests organized by component:

#### `unit/interfaces/`
- **`test_base_interfaces.py`** - All framework interface tests
  - Tests for abstract base classes
  - Interface contract validation
  - Type safety verification

#### `unit/implementations/`
- **`test_selectors.py`** - Comprehensive selector implementation tests
  - All 10+ selector types tested
  - Interface compliance verification
  - Fit/transform workflow validation
- **`test_pipeline.py`** - Pipeline implementation tests
  - Basic pipeline functionality
  - Step execution and management
  - Error handling and recovery

### Test Configuration

#### `conftest.py` - Test Fixtures
Comprehensive test fixtures and utilities:
- Sample data generators
- Mock implementations
- Test configuration setup
- Reusable test components

#### `pytest.ini` - Test Configuration
pytest configuration including:
- Test discovery patterns
- Coverage settings
- Plugin configurations
- Output formatting

### Test Logs (`tests/logs/`)
Test execution logs and artifacts:
- Detailed test execution logs
- Performance benchmarks
- Error diagnostics
- Coverage reports

## Test Categories

### 1. Interface Tests (25 tests)
- Abstract base class validation
- Contract compliance checking  
- Type safety verification
- Interface usage patterns

### 2. Selector Tests (37 tests)
- All selector implementations
- Fit/transform workflows
- Feature name handling
- Parameter validation
- Interface compliance

### 3. Pipeline Tests (19 tests)
- Pipeline construction and execution
- Step management and validation
- Error handling and recovery
- Metadata tracking

### 4. Integration Tests (20 tests)
- Data loading and preprocessing
- End-to-end workflows
- Component integration
- Error scenarios

## Running Tests

### Run All Tests
```bash
pytest tests/ -v
```

### Run Specific Test Categories
```bash
# Unit tests only
pytest tests/unit/ -v

# Interface tests
pytest tests/unit/interfaces/ -v

# Implementation tests
pytest tests/unit/implementations/ -v

# Integration tests  
pytest tests/test_*.py -v
```

### Run with Coverage
```bash
pytest tests/ --cov=src --cov-report=html
```

## Test Quality Metrics

- **Coverage**: >90% code coverage
- **Success Rate**: 101/101 tests passing (100%)
- **Interface Compliance**: All implementations tested for interface compliance
- **Error Handling**: Comprehensive error scenario testing
- **Performance**: Timing and resource usage validation

## Test Development Guidelines

When adding new tests:

1. **Follow Naming Conventions** - Use descriptive test names
2. **Use Fixtures** - Leverage existing fixtures in `conftest.py`
3. **Test Interfaces** - Ensure interface compliance
4. **Test Error Cases** - Include negative test scenarios
5. **Document Tests** - Clear docstrings for complex tests
6. **Maintain Coverage** - Keep coverage above 90%

## Continuous Integration

Tests are automatically run in CI/CD pipeline:
- Multiple Python versions (3.8-3.11)
- Multiple operating systems (Ubuntu, macOS, Windows)
- Code quality checks (black, mypy)
- Security scanning

The test suite ensures the framework maintains high quality and reliability across all supported environments. 