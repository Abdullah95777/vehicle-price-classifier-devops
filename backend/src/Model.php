<?php
declare(strict_types=1);

namespace VehicleApi;

use RuntimeException;

/**
 * Pure-PHP evaluation of the trained pipeline exported by ml/export_model.py:
 * SimpleImputer(median) -> SelectKBest(k=25) -> RobustScaler -> XGBoost (multi:softprob).
 *
 * XGBoost works in 32-bit floats, so feature values, split thresholds and the running
 * margins are rounded to float32 exactly where XGBoost does it. That keeps the
 * probabilities equal to Python's predict_proba (checked by tests/ParityTest.php).
 */
final class Model
{
    /** @var list<string> */
    public readonly array $classes;
    /** @var list<float> */
    private array $impute;
    /** @var list<int> */
    private array $select;
    /** @var list<float> */
    private array $center;
    /** @var list<float> */
    private array $scale;
    private int $numClass;
    /** @var list<float> */
    private array $baseMargin;
    /**
     * Each tree is flattened to parallel arrays: feature, threshold, yes, no, missing-goes-yes, leaf.
     * @var list<array{f: list<int>, t: list<float>, y: list<int>, n: list<int>, m: list<bool>, v: list<float>}>
     */
    private array $trees = [];

    public function __construct(string $path)
    {
        $raw = @file_get_contents($path);
        if ($raw === false) {
            throw new RuntimeException("Model file not found: $path");
        }
        $m = json_decode($raw, true, 512, JSON_THROW_ON_ERROR);
        $this->classes = $m['classes'];
        $this->impute = array_map('floatval', $m['impute']);
        $this->select = array_map('intval', $m['select']);
        $this->center = array_map('floatval', $m['scale']['center']);
        $this->scale = array_map('floatval', $m['scale']['scale']);
        $this->numClass = (int) $m['xgb']['num_class'];
        $this->baseMargin = array_map(self::f32(...), array_map('floatval', $m['xgb']['base_margin']));
        foreach ($m['xgb']['trees'] as $tree) {
            $flat = ['f' => [], 't' => [], 'y' => [], 'n' => [], 'm' => [], 'v' => []];
            self::flatten($tree, $flat);
            $this->trees[] = $flat;
        }
    }

    /**
     * 50 engineered features -> class probabilities, in $this->classes order.
     *
     * @param list<float> $features
     * @return list<float>
     */
    public function predictProba(array $features): array
    {
        $x = [];
        foreach ($this->select as $j => $col) {
            $v = $features[$col];
            if (is_nan($v)) {
                $v = $this->impute[$col];
            }
            $x[] = self::f32(($v - $this->center[$j]) / $this->scale[$j]);
        }

        $margin = $this->baseMargin;
        foreach ($this->trees as $i => $t) {
            $node = 0;
            while ($t['f'][$node] >= 0) {
                $v = $x[$t['f'][$node]];
                if (is_nan($v)) {
                    $node = $t['m'][$node] ? $t['y'][$node] : $t['n'][$node];
                } else {
                    $node = $v < $t['t'][$node] ? $t['y'][$node] : $t['n'][$node];
                }
            }
            $k = $i % $this->numClass;
            $margin[$k] = self::f32($margin[$k] + $t['v'][$node]);
        }

        // Softmax, as XGBoost computes it (subtract the max for stability).
        $max = max($margin);
        $exp = array_map(static fn (float $z): float => self::f32(exp($z - $max)), $margin);
        $sum = self::f32(array_sum($exp));
        return array_map(static fn (float $e): float => self::f32($e / $sum), $exp);
    }

    /** Round a double to the nearest 32-bit float, as XGBoost stores it. */
    public static function f32(float $v): float
    {
        return unpack('g', pack('g', $v))[1];
    }

    /** Depth-first flatten of the nested {f,t,y,n,m}/{v} tree; returns the node's index. */
    private static function flatten(array $node, array &$flat): int
    {
        $id = count($flat['f']);
        if (array_key_exists('v', $node)) {
            array_push($flat['f'], -1);
            array_push($flat['t'], 0.0);
            array_push($flat['y'], -1);
            array_push($flat['n'], -1);
            array_push($flat['m'], false);
            array_push($flat['v'], self::f32((float) $node['v']));
            return $id;
        }
        array_push($flat['f'], (int) $node['f']);
        array_push($flat['t'], self::f32((float) $node['t']));
        array_push($flat['y'], -1);
        array_push($flat['n'], -1);
        array_push($flat['m'], (bool) $node['m']);
        array_push($flat['v'], 0.0);
        $flat['y'][$id] = self::flatten($node['y'], $flat);
        $flat['n'][$id] = self::flatten($node['n'], $flat);
        return $id;
    }
}
