-- 简体版 DeepSeek Harness 的 MySQL 建表脚本。
-- 所有文本字段使用 utf8mb4，支持中文、日文和 emoji。
CREATE DATABASE IF NOT EXISTS harness_agent
    DEFAULT CHARACTER SET utf8mb4
    DEFAULT COLLATE utf8mb4_unicode_ci;

-- 切换到项目数据库。
USE harness_agent;

-- pages 保存成功抓取并清洗后的网页正文。
CREATE TABLE IF NOT EXISTS pages (
    -- 自增主键，仅用于数据库内部关联。
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    -- 用户请求的规范化 URL。
    url VARCHAR(2048) NOT NULL,
    -- 跟随重定向后的最终 URL。
    final_url VARCHAR(2048) NOT NULL,
    -- 最终 URL 的 SHA-256，作为业务唯一键。
    url_hash CHAR(64) NOT NULL,
    -- HTTP 状态码。
    status_code SMALLINT UNSIGNED NOT NULL,
    -- 页面标题。
    title VARCHAR(512) NOT NULL DEFAULT '',
    -- meta description。
    description VARCHAR(2048) NOT NULL DEFAULT '',
    -- 清洗后的 Markdown 正文。
    markdown LONGTEXT NOT NULL,
    -- 正文 SHA-256，用于增量更新检测。
    content_hash CHAR(64) NOT NULL,
    -- 抓取时间，精确到微秒。
    fetched_at DATETIME(6) NOT NULL,
    -- 本次请求使用的 User-Agent。
    user_agent VARCHAR(512) NOT NULL,
    -- 抓取总耗时。
    elapsed_ms INT UNSIGNED NOT NULL,
    -- 原始响应字节数。
    response_bytes INT UNSIGNED NOT NULL,
    -- 正文是否被截断。
    truncated TINYINT(1) NOT NULL DEFAULT 0,
    -- 创建时间由数据库维护。
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    -- 更新时间在 UPSERT 时自动刷新。
    updated_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
        ON UPDATE CURRENT_TIMESTAMP(6),
    -- 主键和唯一约束。
    PRIMARY KEY (id),
    UNIQUE KEY uk_pages_url_hash (url_hash),
    -- 常用查询索引。
    KEY idx_pages_fetched_at (fetched_at),
    KEY idx_pages_content_hash (content_hash)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- 可选的运行观测表：记录每次 Agent 任务的聚合指标。
-- 当前最小版本不强制写入，保留给后续指标看板扩展。
CREATE TABLE IF NOT EXISTS task_runs (
    -- 任务主键。
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT,
    -- 会话 ID 与 tracing 文件对应。
    session_id VARCHAR(64) NOT NULL,
    -- 原始任务文本。
    task TEXT NOT NULL,
    -- 任务状态。
    status VARCHAR(16) NOT NULL,
    -- 模型调用轮数。
    iterations INT UNSIGNED NOT NULL DEFAULT 0,
    -- 工具调用次数。
    tool_call_count INT UNSIGNED NOT NULL DEFAULT 0,
    -- 任务耗时。
    elapsed_ms INT UNSIGNED NOT NULL DEFAULT 0,
    -- 失败原因。
    error_message TEXT NULL,
    -- 创建时间。
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    -- 主键与查询索引。
    PRIMARY KEY (id),
    UNIQUE KEY uk_task_runs_session_id (session_id),
    KEY idx_task_runs_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

