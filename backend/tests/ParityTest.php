<?php
declare(strict_types=1);

namespace VehicleApi\Tests;

use PHPUnit\Framework\Attributes\DataProvider;
use PHPUnit\Framework\TestCase;
use VehicleApi\Features;
use VehicleApi\Model;

/**
 * The PHP port must give the same features and probabilities as the Python pipeline.
 * fixtures/parity_cases.json is written by ml/export_model.py from model.joblib.
 */
final class ParityTest extends TestCase
{
    private static ?Model $model = null;

    public static function cases(): iterable
    {
        $cases = json_decode((string) file_get_contents(__DIR__ . '/fixtures/parity_cases.json'), true);
        foreach ($cases as $i => $case) {
            yield "case $i" => [$case['input'], $case['features'], $case['proba']];
        }
    }

    #[DataProvider('cases')]
    public function testMatchesPython(array $input, array $features, array $proba): void
    {
        $row = [];
        foreach (Features::RAW_INPUTS as $k) {
            $row[$k] = $input[$k] ?? null;
        }
        $got = Features::engineer($row);
        foreach ($features as $j => $want) {
            $name = Features::NAMES[$j];
            if ($want === null) {
                $this->assertNan($got[$j], $name);
            } else {
                $this->assertSame((float) $want, $got[$j], $name);
            }
        }

        self::$model ??= new Model(dirname(__DIR__) . '/model/model.json');
        $p = self::$model->predictProba($got);
        foreach ($proba as $k => $want) {
            // XGBoost sums in float32; allow a couple of float32 rounding steps.
            $this->assertEqualsWithDelta($want, $p[$k], 1e-6);
        }
    }
}
