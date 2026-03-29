#!/usr/bin/env node

/**
 * MPI Ghost Detector CLI
 * TypeScript/Node.js CLI for calling Python backend
 */

import { Command } from 'commander';
import { spawn } from 'child_process';
import * as path from 'path';
import * as fs from 'fs';
import axios from 'axios';
import dotenv from 'dotenv';
import chalk from 'chalk';
import ora from 'ora';

// Load environment variables
dotenv.config();

// Get the Python backend path (project root = mpi-ghost-detector directory)
const PROJECT_ROOT = path.resolve(__dirname, '../..');
const PYTHON_BACKEND = path.join(PROJECT_ROOT, 'src');

// Ensure Python executable path based on platform
const PYTHON_CMD = process.platform === 'win32' ? 'python' : 'python3';

// ==================== Global CLI Options ====================
let VERBOSE = false;
let QUIET = false;

/**
 * Logger utility respecting verbose/quiet modes
 */
const logger = {
  info: (msg: string, ...args: any[]) => {
    if (!QUIET) console.log(chalk.blue('ℹ'), msg, ...args);
  },
  success: (msg: string, ...args: any[]) => {
    if (!QUIET) console.log(chalk.green('✓'), msg, ...args);
  },
  warn: (msg: string, ...args: any[]) => {
    if (!QUIET) console.log(chalk.yellow('⚠'), msg, ...args);
  },
  error: (msg: string, ...args: any[]) => {
    console.error(chalk.red('✗'), msg, ...args);
  },
  verbose: (msg: string, ...args: any[]) => {
    if (VERBOSE) console.log(chalk.gray('[VERBOSE]'), msg, ...args);
  },
  debug: (msg: string, ...args: any[]) => {
    if (VERBOSE) console.log(chalk.gray('[DEBUG]'), msg, ...args);
  }
};

// ==================== Configuration Loading ====================
interface CLIConfig {
  verbose?: boolean;
  quiet?: boolean;
  showProgress?: boolean;
  colorOutput?: boolean;
  tableStyle?: string;
  defaultThreshold?: number;
  defaultOutputFormat?: string;
}

const DEFAULT_CONFIG: CLIConfig = {
  showProgress: true,
  colorOutput: true,
  tableStyle: 'rounded',
  defaultThreshold: 0.5,
  defaultOutputFormat: 'table'
};

function loadConfig(): CLIConfig {
  const configPath = path.join(PROJECT_ROOT, 'config.yaml');
  try {
    if (fs.existsSync(configPath)) {
      const content = fs.readFileSync(configPath, 'utf-8');
      // Simple YAML parser for key: value pairs
      const config: CLIConfig = { ...DEFAULT_CONFIG };
      const lines = content.split('\n');
      for (const line of lines) {
        const trimmed = line.trim();
        if (trimmed && !trimmed.startsWith('#')) {
          const [key, ...valueParts] = trimmed.split(':');
          if (key && valueParts.length > 0) {
            const value = valueParts.join(':').trim();
            const k = key.trim();
            if (value === 'true' || value === 'false') {
              (config as any)[k] = value === 'true';
            } else if (!isNaN(Number(value))) {
              (config as any)[k] = Number(value);
            } else {
              (config as any)[k] = value;
            }
          }
        }
      }
      return config;
    }
  } catch (e) {
    // Ignore config loading errors
  }
  return DEFAULT_CONFIG;
}

const cliConfig = loadConfig();

/**
 * Execute Python script and return parsed JSON result
 */
function runPythonScript(scriptName: string, args: string[] = []): Promise<any> {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(PYTHON_BACKEND, scriptName);
    const child = spawn(PYTHON_CMD, [scriptPath, ...args], {
      cwd: PROJECT_ROOT,
      env: process.env,
      shell: true
    });

    let stdout = '';
    let stderr = '';

    child.stdout.on('data', (data) => {
      stdout += data.toString();
    });

    child.stderr.on('data', (data) => {
      stderr += data.toString();
    });

    child.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`Python script failed: ${stderr}`));
        return;
      }
      try {
        const result = stdout.trim() ? JSON.parse(stdout.trim()) : { success: true };
        resolve(result);
      } catch (e) {
        // If not JSON, return raw output
        resolve({ output: stdout.trim(), success: true });
      }
    });

    child.on('error', (err) => {
      reject(err);
    });
  });
}

/**
 * Execute Python module function via -c (inline code)
 */
function runPythonModule(moduleName: string, functionName: string, args: Record<string, any> = {}): Promise<any> {
  return new Promise((resolve, reject) => {
    const argsStr = JSON.stringify(args);
    const code = `
import sys
sys.path.insert(0, '${PYTHON_BACKEND.replace(/\\/g, '\\\\')}')
from ${moduleName} import ${functionName}
import json
result = ${functionName}(**json.loads('${argsStr}'))
print(json.dumps(result, ensure_ascii=False, default=str))
`;
    const child = spawn(PYTHON_CMD, ['-c', code], {
      cwd: PROJECT_ROOT,
      env: process.env,
      shell: true
    });

    let stdout = '';
    let stderr = '';

    child.stdout.on('data', (data) => {
      stdout += data.toString();
    });

    child.stderr.on('data', (data) => {
      stderr += data.toString();
    });

    child.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`Python module failed: ${stderr}`));
        return;
      }
      try {
        const result = JSON.parse(stdout.trim());
        resolve(result);
      } catch (e) {
        reject(new Error(`Failed to parse result: ${stdout}`));
      }
    });

    child.on('error', (err) => {
      reject(err);
    });
  });
}

/**
 * Run Python CLI command (src/cli.py) and return parsed JSON result
 */
function runPythonCLI(command: string, args: string[] = []): Promise<any> {
  return new Promise((resolve, reject) => {
    const cliPath = path.join(PYTHON_BACKEND, 'cli.py');
    const child = spawn(PYTHON_CMD, [cliPath, command, ...args], {
      cwd: PROJECT_ROOT,
      env: process.env,
      shell: true
    });

    let stdout = '';
    let stderr = '';
    let lastLine = '';

    child.stdout.on('data', (data) => {
      const text = data.toString();
      stdout += text;
      lastLine = text.split('\n').pop() || lastLine;
      // Try to parse JSON from last line for progress updates
      try {
        const parsed = JSON.parse(lastLine.trim());
        if (parsed.success !== undefined) {
          // Final result line
        }
      } catch (e) {
        // Not JSON yet, might be progress
      }
    });

    child.stderr.on('data', (data) => {
      stderr += data.toString();
    });

    child.on('close', (code) => {
      if (code !== 0) {
        reject(new Error(`Python CLI failed: ${stderr}`));
        return;
      }
      try {
        // Find the JSON result in stdout (last line that parses as JSON)
        const lines = stdout.trim().split('\n');
        for (let i = lines.length - 1; i >= 0; i--) {
          try {
            const result = JSON.parse(lines[i].trim());
            resolve(result);
            return;
          } catch (e) {
            // Continue searching
          }
        }
        // If no JSON found, return success
        resolve({ success: true, output: stdout.trim() });
      } catch (e) {
        reject(new Error(`Failed to parse result: ${stdout}`));
      }
    });

    child.on('error', (err) => {
      reject(err);
    });
  });
}

// CLI Program setup
const program = new Command();

program
  .name('mpi-ghost')
  .description('MPI幽灵患者检测器 - 医院主索引去重工具')
  .version('0.1.0')
  .option('-v, --verbose', '显示详细日志', () => { VERBOSE = true; })
  .option('-q, --quiet', '静默模式，只显示错误', () => { QUIET = true; })
  .option('--no-color', '禁用彩色输出')
  .option('--config <path>', '指定配置文件路径');

// Parse global options first
program.parse(process.argv);

// Apply config file settings if provided
const options = program.opts();
if (options.config) {
  try {
    const customConfig = JSON.parse(fs.readFileSync(options.config, 'utf-8'));
    Object.assign(cliConfig, customConfig);
  } catch (e) {
    logger.error('配置文件加载失败:', (e as Error).message);
  }
}

// Disable colors if --no-color is specified
if (options.noColor) {
  chalk.level = 0;
}

// Import command
program
  .command('import')
  .description('导入MPI数据文件')
  .requiredOption('-f, --file <path>', 'CSV/Excel文件路径')
  .option('-t, --type <type>', '文件类型: csv或excel', 'csv')
  .action(async (options) => {
    logger.info(chalk.bold('开始导入数据...'));
    logger.verbose(`文件路径: ${options.file}`);

    try {
      // Check if file exists
      if (!fs.existsSync(options.file)) {
        logger.error(`文件不存在 - ${options.file}`);
        process.exit(1);
      }

      // Start progress indicator
      const spinner = ora({ text: '正在读取文件并解析...', color: 'cyan' }).start();

      // Import using Python CLI
      const result = await runPythonCLI('import', ['-f', options.file]);

      spinner.succeed();

      if (!result.success) {
        logger.error(`导入失败: ${result.error || '未知错误'}`);
        process.exit(1);
      }

      console.log();
      logger.success(chalk.bold('导入成功!'));
      console.log(`  ${chalk.gray('记录总数:')} ${chalk.white(result.total_records || 0)}`);
      console.log(`  ${chalk.gray('有效记录:')} ${chalk.green(result.valid_records || 0)}`);
      console.log(`  ${chalk.gray('无效记录:')} ${chalk.red(result.invalid_records || 0)}`);

      if (result.quality_report) {
        console.log();
        logger.info(chalk.bold('数据质量报告:'));
        console.log(`  ${chalk.gray('总体完整率:')} ${chalk.white((result.quality_report.overall_completeness * 100).toFixed(1))}%`);
        if (result.quality_report.field_stats) {
          for (const [field, stats] of Object.entries(result.quality_report.field_stats)) {
            const completeness = ((stats as any).completeness * 100).toFixed(1);
            const color = parseFloat(completeness) >= 80 ? chalk.green : parseFloat(completeness) >= 60 ? chalk.yellow : chalk.red;
            console.log(`  ${chalk.gray(field + ':')} ${color(completeness)}%`);
          }
        }
      }
    } catch (error: any) {
      logger.error('导入失败:', error.message);
      process.exit(1);
    }
  });

// Detect command
program
  .command('detect')
  .description('执行幽灵患者检测')
  .requiredOption('-f, --file <path>', 'CSV/Excel文件路径')
  .option('--threshold <value>', 'LSH相似度阈值 (0.5-0.9)', '0.5')
  .option('-o, --output <path>', '输出结果文件路径', 'data/detection_results.json')
  .action(async (options) => {
    logger.info(chalk.bold('开始检测...'));
    logger.verbose(`文件路径: ${options.file}`);
    logger.verbose(`LSH阈值: ${options.threshold}`);

    try {
      // Resolve file path relative to PROJECT_ROOT
      const inputFile = path.isAbsolute(options.file)
        ? options.file
        : path.resolve(PROJECT_ROOT, options.file);

      // Resolve output path relative to PROJECT_ROOT
      const outputPath = options.output
        ? (path.isAbsolute(options.output) ? options.output : path.resolve(PROJECT_ROOT, options.output))
        : path.join(PROJECT_ROOT, 'data/detection_results.json');

      // Build arguments for Python CLI
      const args: string[] = ['-f', inputFile];
      if (options.threshold) {
        args.push('--threshold', options.threshold);
      }
      if (options.output) {
        args.push('--output', outputPath);
      }

      // Run detection via Python CLI
      const spinner = ora({ text: '正在执行幽灵患者检测...', color: 'cyan' }).start();

      const result = await runPythonCLI('detect', args);

      spinner.succeed();

      if (!result.success) {
        logger.error(`检测失败: ${result.error || '未知错误'}`);
        process.exit(1);
      }

      console.log();
      logger.success(chalk.bold('检测完成!'));
      console.log(`  ${chalk.gray('总记录数:')} ${chalk.white(result.total_records || 0)}`);
      console.log(`  ${chalk.gray('聚类数量:')} ${chalk.white(result.total_clusters || 0)}`);
      console.log(`  ${chalk.gray('非单例聚类:')} ${chalk.yellow(result.non_singleton_clusters || 0)}`);
      console.log(`  ${chalk.gray('候选相似对:')} ${chalk.cyan(result.candidate_pairs_count || 0)}`);

      console.log();
      console.log(`  ${chalk.gray('结果已保存至:')} ${chalk.blue(result.output_file || outputPath)}`);

      if (result.report) {
        const report = result.report;
        console.log();
        logger.info(chalk.bold('建议统计:'));
        console.log(`  ${chalk.green('高置信合并:')} ${chalk.white(report.high_confidence_merges || 0)}`);
        console.log(`  ${chalk.yellow('中置信复核:')} ${chalk.white(report.review_suggestions || 0)}`);
        console.log(`  ${chalk.gray('低置信排除:')} ${chalk.white(report.excluded_count || 0)}`);
        if (report.gender_conflict_exclusions > 0) {
          console.log(`    ${chalk.gray('(性别冲突排除:')} ${chalk.white(report.gender_conflict_exclusions)}${chalk.gray(')')}`);
        }
        if (report.birthday_conflict_exclusions > 0) {
          console.log(`    ${chalk.gray('(生日矛盾排除:')} ${chalk.white(report.birthday_conflict_exclusions)}${chalk.gray(')')}`);
        }
      }
    } catch (error: any) {
      logger.error('检测失败:', error.message);
      process.exit(1);
    }
  });

// Results command
program
  .command('results')
  .description('查看检测结果')
  .option('-t, --type <type>', '过滤类型: merge/split/review/all', 'all')
  .option('-c, --min-confidence <value>', '最低置信度', '0')
  .option('-e, --export <path>', '导出CSV文件路径', '')
  .action(async (options) => {
    try {
      const resultsPath = path.join(PROJECT_ROOT, 'data/detection_results.json');

      if (!fs.existsSync(resultsPath)) {
        logger.error('未找到检测结果，请先运行 detect 命令');
        process.exit(1);
      }

      const results = JSON.parse(fs.readFileSync(resultsPath, 'utf-8'));
      const minConfidence = parseFloat(options.minConfidence);

      // Filter suggestions
      let suggestions = results.suggestions || [];

      if (options.type !== 'all') {
        suggestions = suggestions.filter((s: any) => s.suggestion_type?.toLowerCase() === options.type);
      }

      suggestions = suggestions.filter((s: any) => s.confidence >= minConfidence);

      console.log();
      logger.info(chalk.bold(`检测结果 (共 ${suggestions.length} 条)`));
      console.log();

      // Display colored table header
      const header = [
        chalk.white.bold('ID1'.padEnd(12)),
        chalk.white.bold('ID2'.padEnd(12)),
        chalk.white.bold('类型'.padEnd(10)),
        chalk.white.bold('置信度'.padEnd(10)),
        chalk.white.bold('命中规则')
      ].join('');
      console.log(header);
      console.log(chalk.gray('-'.repeat(80)));

      for (const s of suggestions) {
        const id1 = (s.record_id_1 || '').padEnd(12).substring(0, 12);
        const id2 = (s.record_id_2 || '').padEnd(12).substring(0, 12);
        const type = s.suggestion_type || '';
        const typeColor = type === 'merge' ? chalk.green : type === 'split' ? chalk.red : chalk.yellow;
        const typeStr = typeColor(type.padEnd(10).substring(0, 10));
        const conf = s.confidence || 0;
        const confStr = conf >= 0.9 ? chalk.green : conf >= 0.7 ? chalk.yellow : chalk.white;
        const confDisplay = confStr((conf?.toFixed(4) || '0.0000').padEnd(10));
        const ruleNames = s.rule_hits?.map((r: any) => r.rule_name || r.rule || '').filter(Boolean).join('; ') || '-';

        console.log(`${chalk.cyan(id1)}${chalk.cyan(id2)}${typeStr}${confDisplay}${chalk.gray(ruleNames.substring(0, 40))}`);
      }

      // Export if requested
      if (options.export) {
        const exportPath = path.resolve(options.export);
        // Generate proper CSV content
        const header = 'ID1,ID2,MinHash相似度,特征相似度,最终相似度,类型,置信度,理由,命中规则';
        const rows = suggestions.map((s: any) => {
          const ruleNames = s.rule_hits?.map((r: any) => r.rule_name || r.rule || '').filter(Boolean).join('; ') || '';
          return [
            s.record_id_1 || '',
            s.record_id_2 || '',
            (s.minhash_similarity || 0).toFixed(4),
            (s.feature_similarity || 0).toFixed(4),
            (s.final_similarity || 0).toFixed(4),
            s.suggestion_type || '',
            (s.confidence || 0).toFixed(4),
            `"${(s.reason || '').replace(/"/g, '""')}"`,
            `"${ruleNames.replace(/"/g, '""')}"`
          ].join(',');
        });
        const csvContent = [header, ...rows].join('\n');
        fs.writeFileSync(exportPath, '\ufeff' + csvContent, 'utf-8'); // BOM for Excel compatibility
        console.log();
        logger.success(`已导出至: ${exportPath}`);
      }
    } catch (error: any) {
      logger.error('查看结果失败:', error.message);
      process.exit(1);
    }
  });

// Confirm command
program
  .command('confirm')
  .description('执行合并/拆分操作')
  .requiredOption('-i, --id <ids>', '记录ID对，格式: id1,id2')
  .requiredOption('-a, --action <action>', '操作类型: merge/split')
  .option('-r, --results <path>', '结果文件路径', 'data/detection_results.json')
  .option('-f, --file <path>', '原始数据文件路径')
  .option('--dry-run', '预览模式，不实际修改', false)
  .action(async (options) => {
    try {
      const [id1, id2] = options.id.split(',').map((s: string) => s.trim());

      console.log();
      logger.info(chalk.bold(`执行${options.dryRun ? chalk.yellow('[预览]') : ''}操作:`));
      console.log(`  ${chalk.gray('操作:')} ${chalk.white(options.action)}`);
      console.log(`  ${chalk.gray('记录1:')} ${chalk.cyan(id1)}`);
      console.log(`  ${chalk.gray('记录2:')} ${chalk.cyan(id2)}`);

      // 构建参数
      const args: string[] = [
        '-i', options.id,
        '-a', options.action,
        '-r', options.results
      ];

      if (options.file) {
        args.push('-f', options.file);
      }

      if (options.dryRun) {
        args.push('--dry-run');
      }

      const spinner = ora({ text: `正在${options.dryRun ? '预览' : '执行'} ${options.action} 操作...`, color: 'cyan' }).start();

      // 调用Python后端
      const result = await runPythonCLI('confirm', args);

      spinner.succeed();

      if (!result.success) {
        logger.error(`执行失败: ${result.error || '未知错误'}`);
        process.exit(1);
      }

      console.log();
      logger.success(chalk.bold('执行成功!'));
      console.log(`  ${chalk.gray('操作:')} ${chalk.white(result.action)}`);
      console.log(`  ${chalk.gray('记录1:')} ${chalk.cyan(result.record_id_1)}`);
      console.log(`  ${chalk.gray('记录2:')} ${chalk.cyan(result.record_id_2)}`);
      console.log(`  ${chalk.gray('置信度:')} ${chalk.white((result.confidence || 0).toFixed(4))}`);

      if (result.message) {
        console.log(`  ${chalk.gray('消息:')} ${chalk.white(result.message)}`);
      }

      // 显示预览信息（如果是dry-run）
      if (options.dryRun && result.preview) {
        console.log();
        logger.info(`预览信息: ${result.preview}`);
      }

      // 显示合并/拆分数据详情
      if (result.merged_data) {
        console.log();
        logger.info(chalk.bold('合并后数据:'));
        console.log(`  ${chalk.gray('保留ID:')} ${chalk.green(result.merged_data.patient_id)}`);
        console.log(`  ${chalk.gray('合并来源:')} ${chalk.white(result.merged_data.merged_from)}`);
        console.log(`  ${chalk.gray('合并时间:')} ${chalk.gray(result.merged_data.merge_timestamp)}`);
      }

      if (result.split_data) {
        console.log();
        logger.info(chalk.bold('拆分后数据:'));
        console.log(`  ${chalk.gray('记录1 ID:')} ${chalk.green(result.split_data.record1.patient_id)}`);
        console.log(`  ${chalk.gray('记录2 ID:')} ${chalk.green(result.split_data.record2.patient_id)}`);
      }

      // 显示日志条目
      if (result.log_entry) {
        console.log();
        console.log(`  ${chalk.gray('日志时间:')} ${chalk.gray(result.log_entry.timestamp)}`);
        console.log(`  ${chalk.gray('日志状态:')} ${chalk.green(result.log_entry.status)}`);
      }

    } catch (error: any) {
      logger.error('执行失败:', error.message);
      process.exit(1);
    }
  });

// Report command
program
  .command('report')
  .description('生成HTML报告')
  .option('-o, --output <path>', '输出HTML文件路径', 'data/report.html')
  .option('-r, --results <path>', '结果文件路径', 'data/detection_results.json')
  .option('--open', '生成后自动打开浏览器', false)
  .action(async (options) => {
    try {
      // Resolve paths relative to PROJECT_ROOT
      const resultsPath = path.isAbsolute(options.results)
        ? options.results
        : path.resolve(PROJECT_ROOT, options.results);
      const outputPath = path.isAbsolute(options.output)
        ? options.output
        : path.resolve(PROJECT_ROOT, options.output);

      if (!fs.existsSync(resultsPath)) {
        logger.error(`未找到检测结果文件 ${resultsPath}，请先运行 detect 命令`);
        process.exit(1);
      }

      logger.info('正在生成HTML报告...');
      const spinner = ora({ text: '正在调用Python后端生成报告...', color: 'cyan' }).start();

      // Build arguments for Python CLI
      const args: string[] = [
        '-r', resultsPath,
        '-o', outputPath
      ];

      // Call Python backend to generate report
      const result = await runPythonCLI('report', args);

      spinner.succeed();

      if (!result.success) {
        logger.error(`生成报告失败: ${result.error || '未知错误'}`);
        process.exit(1);
      }

      console.log();
      logger.success(chalk.bold(result.message || '报告生成成功!'));
      console.log(`  ${chalk.gray('报告文件:')} ${chalk.blue(result.output_path || outputPath)}`);

      if (options.open) {
        const openCmd = process.platform === 'win32' ? 'start' : 'open';
        require('child_process').exec(`${openCmd} "${result.output_path || outputPath}"`);
      }
    } catch (error: any) {
      logger.error('生成报告失败:', error.message);
      process.exit(1);
    }
  });

// Export command
program
  .command('export')
  .description('导出检测结果到Excel/CSV')
  .requiredOption('-r, --results <path>', '检测结果JSON文件路径')
  .requiredOption('-o, --output <path>', '输出文件路径')
  .option('-f, --format <format>', '导出格式: excel或csv', 'excel')
  .action(async (options) => {
    try {
      // Resolve paths relative to PROJECT_ROOT
      const resultsPath = path.isAbsolute(options.results)
        ? options.results
        : path.resolve(PROJECT_ROOT, options.results);
      const outputPath = path.isAbsolute(options.output)
        ? options.output
        : path.resolve(PROJECT_ROOT, options.output);

      if (!fs.existsSync(resultsPath)) {
        logger.error(`未找到检测结果文件 ${resultsPath}，请先运行 detect 命令`);
        process.exit(1);
      }

      logger.info(`正在导出检测结果到 ${chalk.bold(options.format.toUpperCase())}...`);
      const spinner = ora({ text: '正在调用Python后端导出...', color: 'cyan' }).start();

      // Build arguments for Python CLI
      const args: string[] = [
        '-r', resultsPath,
        '-o', outputPath,
        '-f', options.format
      ];

      // Call Python backend to export
      const result = await runPythonCLI('export', args);

      spinner.succeed();

      if (!result.success) {
        logger.error(`导出失败: ${result.error || '未知错误'}`);
        process.exit(1);
      }

      console.log();
      logger.success(chalk.bold('导出成功!'));
      console.log(`  ${chalk.gray('输出文件:')} ${chalk.blue(result.output_path || outputPath)}`);

      if (result.record_counts) {
        console.log();
        logger.info(chalk.bold('导出统计:'));
        if (result.record_counts.merge > 0) {
          console.log(`  ${chalk.green('合并建议:')} ${chalk.white(result.record_counts.merge + ' 条')}`);
        }
        if (result.record_counts.split > 0) {
          console.log(`  ${chalk.red('拆分建议:')} ${chalk.white(result.record_counts.split + ' 条')}`);
        }
        if (result.record_counts.review > 0) {
          console.log(`  ${chalk.yellow('人工复核:')} ${chalk.white(result.record_counts.review + ' 条')}`);
        }
      }

      if (result.sheets) {
        console.log();
        logger.info(chalk.bold('Excel工作表:'));
        result.sheets.forEach((sheet: string) => {
          console.log(`  ${chalk.gray('-')} ${chalk.white(sheet)}`);
        });
      }
    } catch (error: any) {
      logger.error('导出失败:', error.message);
      process.exit(1);
    }
  });

// Backup command
program
  .command('backup')
  .description('备份MPI数据状态到JSON')
  .requiredOption('-d, --data <path>', 'MPI数据文件路径（CSV/Excel）')
  .requiredOption('-o, --output <path>', '输出JSON文件路径')
  .option('-r, --results <path>', '检测结果JSON文件路径（可选）')
  .action(async (options) => {
    try {
      // Resolve paths relative to PROJECT_ROOT
      const dataPath = path.isAbsolute(options.data)
        ? options.data
        : path.resolve(PROJECT_ROOT, options.data);
      const outputPath = path.isAbsolute(options.output)
        ? options.output
        : path.resolve(PROJECT_ROOT, options.output);

      if (!fs.existsSync(dataPath)) {
        logger.error(`数据文件不存在 ${dataPath}`);
        process.exit(1);
      }

      logger.info('正在备份MPI数据...');
      const spinner = ora({ text: '正在调用Python后端备份...', color: 'cyan' }).start();

      // Build arguments for Python CLI
      const args: string[] = [
        '-d', dataPath,
        '-o', outputPath
      ];

      if (options.results) {
        const resultsPath = path.isAbsolute(options.results)
          ? options.results
          : path.resolve(PROJECT_ROOT, options.results);
        args.push('-r', resultsPath);
      }

      // Call Python backend to backup
      const result = await runPythonCLI('backup', args);

      spinner.succeed();

      if (!result.success) {
        logger.error(`备份失败: ${result.error || '未知错误'}`);
        process.exit(1);
      }

      console.log();
      logger.success(chalk.bold('备份成功!'));
      console.log(`  ${chalk.gray('输出文件:')} ${chalk.blue(result.output_path || outputPath)}`);
      console.log(`  ${chalk.gray('记录数量:')} ${chalk.white(result.records_count || 0)}`);
      if (result.suggestions_count !== undefined) {
        console.log(`  ${chalk.gray('建议数量:')} ${chalk.white(result.suggestions_count)}`);
      }
    } catch (error: any) {
      logger.error('备份失败:', error.message);
      process.exit(1);
    }
  });

/**
 * Generate simple HTML report
 */
function generateHtmlReport(results: any): string {
  const report = results.report || {};
  const suggestions = results.suggestions || [];

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MPI幽灵患者检测报告</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 40px; background: #f5f5f5; }
    .container { max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
    h1 { color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }
    h2 { color: #555; margin-top: 30px; }
    .stats { display: flex; gap: 20px; margin: 20px 0; }
    .stat-card { flex: 1; padding: 20px; background: #f8f9fa; border-radius: 8px; text-align: center; }
    .stat-value { font-size: 32px; font-weight: bold; color: #4CAF50; }
    .stat-label { color: #666; margin-top: 5px; }
    table { width: 100%; border-collapse: collapse; margin: 20px 0; }
    th, td { padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }
    th { background: #4CAF50; color: white; }
    tr:hover { background: #f5f5f5; }
    .tag { display: inline-block; padding: 4px 8px; border-radius: 4px; font-size: 12px; }
    .tag-merge { background: #4CAF50; color: white; }
    .tag-review { background: #FF9800; color: white; }
    .tag-excluded { background: #9E9E9E; color: white; }
    .footer { margin-top: 40px; text-align: center; color: #999; font-size: 14px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>🏥 MPI幽灵患者检测报告</h1>
    <p>生成时间: ${new Date().toLocaleString('zh-CN')}</p>

    <h2>📊 检测统计</h2>
    <div class="stats">
      <div class="stat-card">
        <div class="stat-value">${report.total_records || 0}</div>
        <div class="stat-label">总记录数</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${report.total_clusters || 0}</div>
        <div class="stat-label">聚类数量</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${report.merge_high_count || 0}</div>
        <div class="stat-label">高置信合并</div>
      </div>
      <div class="stat-card">
        <div class="stat-value">${report.review_count || 0}</div>
        <div class="stat-label">需人工复核</div>
      </div>
    </div>

    <h2>📋 建议清单</h2>
    <table>
      <thead>
        <tr>
          <th>记录1</th>
          <th>记录2</th>
          <th>类型</th>
          <th>置信度</th>
          <th>理由</th>
        </tr>
      </thead>
      <tbody>
        ${suggestions.map((s: any) => `
        <tr>
          <td>${s.record1_id || ''}</td>
          <td>${s.record2_id || ''}</td>
          <td><span class="tag tag-${s.type?.toLowerCase() || 'review'}">${s.type || ''}</span></td>
          <td>${(s.confidence || 0).toFixed(2)}</td>
          <td>${s.reason || ''}</td>
        </tr>
        `).join('')}
      </tbody>
    </table>

    <div class="footer">
      <p>由 MPI幽灵患者检测器 v0.1.0 生成</p>
    </div>
  </div>
</body>
</html>`;
}

// Parse and execute commands
program.parse(process.argv);
