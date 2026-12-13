import { Hono } from 'hono'
import { predict } from './routes/predict'


const app = new Hono()

app.get('/', (c) => {
  return c.text('Hello Hono!')
})
app.route('/api', predict)
export default app
