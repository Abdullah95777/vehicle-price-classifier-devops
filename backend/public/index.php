<?php
declare(strict_types=1);

// Front controller for the PHP web server: php -S 0.0.0.0:5000 public/index.php
require __DIR__ . '/../src/Features.php';
require __DIR__ . '/../src/Model.php';
require __DIR__ . '/../src/App.php';

$headers = array_change_key_case(function_exists('getallheaders') ? getallheaders() : [], CASE_LOWER);
[$status, $respHeaders, $body] = VehicleApi\App::fromEnv()->handle(
    $_SERVER['REQUEST_METHOD'] ?? 'GET',
    $_SERVER['REQUEST_URI'] ?? '/',
    $headers,
    (string) file_get_contents('php://input'),
);

http_response_code($status);
foreach ($respHeaders as $name => $value) {
    header("$name: $value");
}
echo $body;
