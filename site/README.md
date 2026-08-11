# Fund Signal Lab

基金量化实验室的公开 Web 应用。前端使用 React，服务端行情代理和量化计算运行在 Cloudflare Worker 环境。

## 特性

- 公开访问，无登录和共享数据库
- 基金搜索、组合编辑、实时计算与 CSV 导出
- 趋势、动能、风险和回撤四维分析
- 数据源失败时提供逐基金降级提示
- 持仓信息仅保存在浏览器本地

## 开发

```bash
npm install
npm run dev
```

## 验证

```bash
npm run build
npm test
npm run lint
```

本应用仅用于学习与研究，不构成投资建议。
